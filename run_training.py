"""
DKD Training runner — self-contained script that wires together:
  - fairseq data loading (bilingual + monolingual)
  - DKDTransformerModel with EMA teacher
  - kNN datastore (FAISS)
  - DKDCriterion (CE + kNN-KD + consistency + mono self-distillation)
  - Adam + inverse-sqrt LR schedule
  - BLEU evaluation at the end

Usage:
  python run_training.py
"""

import os, sys, math, logging, argparse
import torch
import torch.nn.functional as F

# Add project dir to path so flat imports work
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
    stream=sys.stdout,
)
logger = logging.getLogger("dkd.run")

# Suppress TF noise
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# ── Register DKD components ──────────────────────────────────────────────────
import dkd_model       # noqa: registers dkd_transformer
import dkd_criterion   # noqa: registers dkd_criterion
import dkd_task        # noqa: registers dkd_translation

from knn_datastore import KNNDatastore
from fairseq import tasks, utils
from fairseq.data import data_utils
from fairseq import optim as foptim
from fairseq.optim import lr_scheduler as flr


# ── Config ───────────────────────────────────────────────────────────────────
DATA_BIN   = "data-bin/iwslt14.de-en"
MONO_BIN   = "data-bin/mono"
SAVE_DIR   = "checkpoints/dkd_iwslt14"
RESULTS    = "results/dkd_iwslt14"
DATASTORE  = "datastore/iwslt14_norm"

# Training hyper-params (Table 2 of paper, scaled for single GTX 1650)
MAX_TOKENS  = 2048          # reduced for 4GB GTX 1650 stability
MAX_UPDATES = 5_000         # reduced from 100k — full run needs 4xV100 GPU FAISS
WARMUP      = 500
LR          = 5e-4
DROPOUT     = 0.3
LABEL_SMOOTH = 0.1

# DKD hyper-params (paper Section 4.4)
KD_ALPHA    = 1.0
CONSIST_MU  = 0.5
CONSIST_GAMMA = 40.0
WORD_DROP   = 0.1
EMA_START   = 0.996
EMA_END     = 1.0
KNN_K       = 8
KNN_TEMP    = 10.0

os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(DATASTORE, exist_ok=True)


# ── Build args namespace ─────────────────────────────────────────────────────
def make_args():
    from argparse import Namespace
    args = Namespace(
        # Task
        task="dkd_translation",
        source_lang="de", target_lang="en",
        data=DATA_BIN,
        mono_data=MONO_BIN,
        mono_ratio=1.0,
        dataset_impl="mmap",
        left_pad_source=True, left_pad_target=False,
        max_source_positions=1024, max_target_positions=1024,
        upsample_primary=1,
        num_batch_buckets=0,
        required_seq_len_multiple=1,
        # fairseq TranslationTask required fields
        train_subset="train",
        valid_subset="valid",
        gen_subset="test",
        load_alignments=False,
        truncate_source=False,
        prepend_bos=False,
        append_source_id=False,
        lang_pairs=None,
        num_shards=1, shard_id=0,
        # eval_bleu fields (fairseq 0.12)
        eval_bleu=False, eval_bleu_args="{}",
        eval_bleu_detok="space", eval_bleu_detok_args="{}",
        eval_bleu_remove_bpe=None, eval_bleu_print_samples=False,
        eval_tokenized_bleu=False,
        # criterion name
        criterion="dkd_criterion",
        # Arch
        arch="dkd_transformer_iwslt_de_en",
        encoder_embed_dim=256, decoder_embed_dim=256,
        encoder_ffn_embed_dim=1024, decoder_ffn_embed_dim=1024,
        encoder_attention_heads=4, decoder_attention_heads=4,
        encoder_layers=6, decoder_layers=6,
        encoder_normalize_before=False, decoder_normalize_before=False,
        encoder_learned_pos=False, decoder_learned_pos=False,
        attention_dropout=0.0, activation_dropout=0.0,
        dropout=DROPOUT,
        adaptive_softmax_cutoff=None,
        share_decoder_input_output_embed=True,
        share_all_embeddings=False,
        no_token_positional_embeddings=False,
        adaptive_input=False,
        decoder_output_dim=256,
        decoder_input_dim=256,
        # DKD
        ema_momentum_start=EMA_START,
        ema_momentum_end=EMA_END,
        kd_alpha=KD_ALPHA,
        consistency_mu=CONSIST_MU,
        consistency_gamma=CONSIST_GAMMA,
        word_dropout_prob=WORD_DROP,
        self_distill_loss="kl",
        # Criterion
        label_smoothing=LABEL_SMOOTH,
        sentence_avg=False,
        # kNN
        datastore_path=DATASTORE,
        datastore_size=2_000_000,
        knn_k=KNN_K,
        knn_temperature=1.0,   # τ=1.0 after L2 normalisation (keys normalised)
        rebuild_datastore=False,
        total_train_steps=MAX_UPDATES,
        # Optimizer
        optimizer="adam",
        adam_betas="(0.9, 0.98)",
        adam_eps=1e-8,
        weight_decay=0.0,
        lr=[LR],
        clip_norm=0.0,
        # LR scheduler
        lr_scheduler="inverse_sqrt",
        warmup_updates=WARMUP,
        warmup_init_lr=1e-7,
        min_lr=1e-9,
        # Training
        max_tokens=MAX_TOKENS,
        batch_size=None,
        max_update=MAX_UPDATES,
        update_freq=[1],
        seed=1,
        num_workers=0,
        required_batch_size_multiple=8,
        log_interval=100,
        save_interval_updates=5_000,
        save_dir=SAVE_DIR,
        no_epoch_checkpoints=True,
        keep_last_epochs=1,
        # Misc
        cpu=False,
        fp16=False,
        empty_cache_freq=0,
        all_gather_list_size=16384,
        suppress_crashes=False,
    )
    return args


# ── Helpers ──────────────────────────────────────────────────────────────────
def move_to_cuda(sample):
    if torch.cuda.is_available():
        return utils.move_to_cuda(sample)
    return sample


def inverse_sqrt_lr(step, warmup_steps, warmup_init_lr, lr):
    """Mimics fairseq inverse_sqrt schedule."""
    if step < warmup_steps:
        return warmup_init_lr + step * (lr - warmup_init_lr) / warmup_steps
    return lr * math.sqrt(warmup_steps) / math.sqrt(step)


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    args = make_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # ── Task & data ──────────────────────────────────────────────────────────
    logger.info("Setting up task...")
    task = tasks.setup_task(args)
    task.load_dataset("train", epoch=1)
    task.load_dataset("valid")
    logger.info(f"Train: {len(task.dataset('train'))} bilingual pairs")
    if task.mono_dataset:
        logger.info(f"Mono:  {len(task.mono_dataset)} sentences")

    # ── Model ────────────────────────────────────────────────────────────────
    logger.info("Building model...")
    model = task.build_model(args).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model params: {n_params:,}")

    # ── Criterion ────────────────────────────────────────────────────────────
    from dkd_criterion import DKDCriterion
    criterion = DKDCriterion(task, args)
    criterion.padding_idx = task.tgt_dict.pad()

    # ── kNN Datastore ────────────────────────────────────────────────────────
    logger.info("Building kNN datastore...")
    datastore = task.build_datastore(model, args)
    criterion.datastore = datastore

    # ── Optimizer ────────────────────────────────────────────────────────────
    logger.info("Building optimizer...")
    optimizer = foptim.build_optimizer(args, model.parameters())

    # ── Resume if checkpoint exists ──────────────────────────────────────────
    start_step = 0
    ckpt_path = os.path.join(SAVE_DIR, "checkpoint_last.pt")
    if os.path.exists(ckpt_path):
        state = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(state["model"])
        start_step = state.get("step", 0)
        logger.info(f"Resumed from step {start_step}")

    # ── Training loop ────────────────────────────────────────────────────────
    logger.info("Starting training...")
    model.train()

    global_step = start_step
    epoch = 1
    running = {k: 0.0 for k in ["loss", "ce", "knn_kd", "con", "mono"]}
    log_interval = args.log_interval

    def get_itr(ep):
        return task.get_batch_iterator(
            dataset=task.dataset("train"),
            max_tokens=args.max_tokens,
            max_sentences=None,
            max_positions=task.max_positions(),
            ignore_invalid_inputs=True,
            required_batch_size_multiple=args.required_batch_size_multiple,
            seed=args.seed + ep,
            num_workers=args.num_workers,
            epoch=ep,
        ).next_epoch_itr(shuffle=True)

    itr = get_itr(epoch)
    optimizer.zero_grad()

    while global_step < args.max_update:
        for sample in itr:
            if global_step >= args.max_update:
                break

            # LR schedule (manual inverse sqrt — avoids fairseq lr_scheduler API quirks)
            lr = inverse_sqrt_lr(
                max(global_step, 1),
                args.warmup_updates,
                args.warmup_init_lr,
                args.lr[0],
            )
            for pg in optimizer.optimizer.param_groups:
                pg["lr"] = lr

            sample = move_to_cuda(sample)

            # Attach monolingual batch
            if task.mono_dataset is not None:
                bs = sample["net_input"]["src_tokens"].size(0)
                sample["mono_input"] = task.sample_mono_batch(bs, device)
            else:
                sample["mono_input"] = None

            # Set epoch for β schedule
            criterion.current_epoch = epoch

            # Forward + backward (with CUDA error recovery)
            try:
                loss, sample_size, log = criterion(model, sample, reduce=True)
                loss = loss / sample_size
            except RuntimeError as e:
                if "CUDA" in str(e):
                    logger.warning(f"CUDA error at step {global_step}, skipping batch: {e}")
                    optimizer.zero_grad()
                    torch.cuda.empty_cache()
                    global_step += 1
                    continue
                raise
            loss.backward()

            if args.clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_norm)

            optimizer.step()
            optimizer.zero_grad()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # EMA teacher update (Eq. 11)
            model.update_teacher_ema(global_step, args.max_update)

            global_step += 1

            # Accumulate for logging
            running["loss"] += log.get("loss", 0.0) / sample_size if sample_size else 0
            running["ce"]   += log.get("loss_ce", 0.0)
            running["knn_kd"] += log.get("loss_knn_kd", 0.0)
            running["con"]  += log.get("loss_consistency", 0.0)
            running["mono"] += log.get("loss_mono_self_distill", 0.0)

            if global_step % log_interval == 0:
                beta = criterion._consistency_weight()
                logger.info(
                    f"step {global_step:6d} | lr {lr:.2e} | beta {beta:.4f} | "
                    f"loss {running['loss']/log_interval:.4f} | "
                    f"CE {running['ce']/log_interval:.4f} | "
                    f"kNN-KD {running['knn_kd']/log_interval:.4f} | "
                    f"con {running['con']/log_interval:.4f} | "
                    f"mono {running['mono']/log_interval:.4f}"
                )
                for k in running:
                    running[k] = 0.0

            if global_step % args.save_interval_updates == 0:
                ckpt = os.path.join(SAVE_DIR, f"checkpoint_step{global_step}.pt")
                torch.save({"args": vars(args), "model": model.state_dict(),
                            "step": global_step, "epoch": epoch}, ckpt)
                # Also save as "last" for resuming
                torch.save({"args": vars(args), "model": model.state_dict(),
                            "step": global_step, "epoch": epoch},
                           os.path.join(SAVE_DIR, "checkpoint_last.pt"))
                logger.info(f"Saved {ckpt}")

        epoch += 1
        itr = get_itr(epoch)

    # Final checkpoint
    final = os.path.join(SAVE_DIR, "checkpoint_final.pt")
    torch.save({"args": vars(args), "model": model.state_dict(),
                "step": global_step}, final)
    logger.info(f"Training done. Saved {final}")

    # ── Evaluation (BLEU) ───────────────────────────────────────────────────
    task.load_dataset("test")
    evaluate(model, task, args, device)


def evaluate(model, task, args, device):
    """Generate translations on test set and compute BLEU."""
    import sacrebleu
    from fairseq.sequence_generator import SequenceGenerator

    logger.info("Running evaluation on test set...")
    model.eval()

    generator = SequenceGenerator(
        [model],
        task.tgt_dict,
        beam_size=5,
        max_len_a=1.2,
        max_len_b=10,
        len_penalty=1.0,
        unk_penalty=0.0,
    )

    test_itr = task.get_batch_iterator(
        dataset=task.dataset("test"),
        max_tokens=4096,
        max_sentences=128,
        max_positions=task.max_positions(),
        ignore_invalid_inputs=True,
        required_batch_size_multiple=1,
        seed=1,
        num_workers=0,
        epoch=1,
    ).next_epoch_itr(shuffle=False)

    hyps, refs = [], []
    with torch.no_grad():
        for sample in test_itr:
            sample = utils.move_to_cuda(sample) if torch.cuda.is_available() else sample
            translations = task.inference_step(generator, [model], sample)
            for i, (_, hyp_list) in enumerate(zip(sample["id"], translations)):
                hyp_tokens = hyp_list[0]["tokens"].int().cpu()
                hyp_str = task.tgt_dict.string(hyp_tokens, bpe_symbol="@@",
                                               escape_unk=True)
                ref_tokens = utils.strip_pad(sample["target"][i], task.tgt_dict.pad())
                ref_str = task.tgt_dict.string(ref_tokens, bpe_symbol="@@",
                                               escape_unk=True)
                hyps.append(hyp_str)
                refs.append(ref_str)

    bleu = sacrebleu.corpus_bleu(hyps, [refs])
    logger.info(f"Test BLEU: {bleu.score:.2f}")

    # Save outputs
    out_path = os.path.join(RESULTS, "generate.out")
    with open(out_path, "w", encoding="utf-8") as f:
        for h, r in zip(hyps, refs):
            f.write(f"H: {h}\nR: {r}\n\n")
    logger.info(f"Translations saved to {out_path}")

    bleu_path = os.path.join(RESULTS, "bleu.txt")
    with open(bleu_path, "w") as f:
        f.write(str(bleu) + "\n")
    logger.info(f"BLEU score saved to {bleu_path}")

    return bleu.score


if __name__ == "__main__":
    main()
