"""
Standalone evaluation: load trained DKD checkpoint and compute BLEU on test set.
"""
import os, sys, warnings, logging
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
    stream=sys.stdout,
)
logger = logging.getLogger("dkd.eval")

import torch
import dkd_model, dkd_criterion, dkd_task   # noqa: side-effect registration
from fairseq import tasks, utils
from fairseq.sequence_generator import SequenceGenerator
import sacrebleu

from run_training import make_args

CKPT_PATH = "checkpoints/dkd_iwslt14/checkpoint_final.pt"
RESULTS = "results/dkd_iwslt14"
os.makedirs(RESULTS, exist_ok=True)


def main():
    args = make_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Setup task and load all splits
    logger.info("Setting up task & loading datasets...")
    task = tasks.setup_task(args)
    task.load_dataset("train", epoch=1)   # needed so task knows dicts/dataset_impl
    task.load_dataset("test")
    logger.info(f"Test: {len(task.dataset('test'))} sentence pairs")

    # Rebuild model and load weights
    logger.info(f"Loading checkpoint: {CKPT_PATH}")
    model = task.build_model(args).to(device)
    state = torch.load(CKPT_PATH, map_location=device)
    model.load_state_dict(state["model"], strict=False)
    model.eval()
    logger.info(f"Trained for {state.get('step', '?')} steps")

    # Generator
    generator = SequenceGenerator(
        [model], task.tgt_dict,
        beam_size=5, max_len_a=1.2, max_len_b=10,
        len_penalty=1.0, unk_penalty=0.0,
    )

    test_itr = task.get_batch_iterator(
        dataset=task.dataset("test"),
        max_tokens=2048, max_sentences=64,
        max_positions=task.max_positions(),
        ignore_invalid_inputs=True,
        required_batch_size_multiple=1,
        seed=1, num_workers=0, epoch=1,
    ).next_epoch_itr(shuffle=False)

    logger.info("Generating translations...")
    hyps, refs = [], []
    with torch.no_grad():
        for i, sample in enumerate(test_itr):
            sample = utils.move_to_cuda(sample) if torch.cuda.is_available() else sample
            translations = task.inference_step(generator, [model], sample)
            for j, hyp_list in enumerate(translations):
                hyp_tokens = hyp_list[0]["tokens"].int().cpu()
                hyp_str = task.tgt_dict.string(hyp_tokens, bpe_symbol="@@", escape_unk=True)
                ref_tokens = utils.strip_pad(sample["target"][j], task.tgt_dict.pad())
                ref_str = task.tgt_dict.string(ref_tokens, bpe_symbol="@@", escape_unk=True)
                hyps.append(hyp_str)
                refs.append(ref_str)
            if i % 5 == 0:
                logger.info(f"  ...{len(hyps)} translations done")

    bleu = sacrebleu.corpus_bleu(hyps, [refs])
    logger.info(f"==== Test BLEU: {bleu.score:.2f} ====")

    # Save outputs
    with open(os.path.join(RESULTS, "generate.out"), "w", encoding="utf-8") as f:
        for h, r in zip(hyps, refs):
            f.write(f"H: {h}\nR: {r}\n\n")
    with open(os.path.join(RESULTS, "bleu.txt"), "w") as f:
        f.write(str(bleu) + "\n")
    logger.info(f"Saved to {RESULTS}/")


if __name__ == "__main__":
    main()
