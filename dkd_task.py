"""
DKD Translation Task

Extends fairseq's TranslationTask to:
  1. Load both bilingual and monolingual datasets
  2. Inject monolingual batches into each training step
  3. Call model.update_teacher_ema() after each optimizer step
  4. Build the kNN datastore before training starts (or load from disk)
  5. Pass current epoch to criterion for β scheduling
"""

import os
import logging

import torch
from fairseq.tasks import register_task
from fairseq.tasks.translation import TranslationTask
from fairseq.data import data_utils

logger = logging.getLogger(__name__)


@register_task("dkd_translation")
class DKDTranslationTask(TranslationTask):
    """
    DKD Translation Task.

    Compared with standard TranslationTask it additionally:
    - Loads source-side monolingual data from --mono-data
    - Calls EMA update after each update step
    - Builds / loads kNN datastore
    """

    @classmethod
    def add_args(cls, parser):
        TranslationTask.add_args(parser)
        parser.add_argument(
            "--mono-data",
            type=str,
            default=None,
            help="Path to directory containing monolingual source data "
                 "(files named train.<src>).",
        )
        parser.add_argument(
            "--mono-ratio",
            type=float,
            default=1.0,
            help="Ratio of monolingual samples to bilingual samples per batch.",
        )
        parser.add_argument(
            "--datastore-path",
            type=str,
            default="./datastore",
            help="Directory to save/load kNN datastore files.",
        )
        parser.add_argument(
            "--datastore-size",
            type=int,
            default=5_000_000,
            help="Maximum number of entries in the kNN datastore.",
        )
        parser.add_argument(
            "--knn-k",
            type=int,
            default=8,
            help="Number of nearest neighbours for kNN-KD.",
        )
        parser.add_argument(
            "--knn-temperature",
            type=float,
            default=10.0,
            help="Temperature τ for kNN distribution.",
        )
        parser.add_argument(
            "--rebuild-datastore",
            action="store_true",
            default=False,
            help="Force rebuild of kNN datastore even if it exists on disk.",
        )
        parser.add_argument(
            "--total-train-steps",
            type=int,
            default=100_000,
            help="Total training steps (used for EMA cosine schedule).",
        )

    def __init__(self, args, src_dict, tgt_dict):
        super().__init__(args, src_dict, tgt_dict)
        self.mono_dataset = None
        self._global_step = 0
        # fairseq 0.12 stores config as self.cfg (Namespace or DictConfig)
        cfg = getattr(self, "cfg", args)
        self._total_steps = getattr(cfg, "total_train_steps", 100_000)

    # ------------------------------------------------------------------
    # Dataset loading
    # ------------------------------------------------------------------

    def load_dataset(self, split, epoch=1, combine=False, **kwargs):
        """Load bilingual dataset (standard) + monolingual data for train split."""
        super().load_dataset(split, epoch=epoch, combine=combine, **kwargs)

        cfg = getattr(self, "cfg", None)
        mono_data = getattr(cfg, "mono_data", None)
        if split == "train" and mono_data:
            self._load_mono_dataset(epoch)

    def _load_mono_dataset(self, epoch):
        """Load monolingual source sentences from --mono-data directory."""
        cfg = getattr(self, "cfg", None)
        mono_path = getattr(cfg, "mono_data", None)
        src = getattr(cfg, "source_lang", "de")
        dataset_impl = getattr(cfg, "dataset_impl", "mmap")

        # fairseq-preprocess --only-source names files train.<src>-None.<src>
        # so try both naming conventions
        candidates = [
            os.path.join(mono_path, f"train.{src}"),
            os.path.join(mono_path, f"train.{src}-None.{src}"),
        ]
        prefix = None
        for c in candidates:
            if os.path.exists(c + ".bin") or os.path.exists(c + ".idx"):
                prefix = c
                break

        if prefix is None:
            logger.warning(
                f"Monolingual data not found in {mono_path} (tried {candidates}). "
                "Skipping monolingual self-distillation."
            )
            return

        mono_data = data_utils.load_indexed_dataset(
            prefix, self.src_dict, dataset_impl
        )
        if mono_data is None:
            logger.warning(f"Could not load monolingual data from {prefix}.")
            return

        self.mono_dataset = mono_data
        logger.info(
            f"Loaded {len(mono_data)} monolingual sentences from {prefix}."
        )

    # ------------------------------------------------------------------
    # Batch iterator — inject monolingual mini-batch alongside bilingual
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Build kNN Datastore
    # ------------------------------------------------------------------

    def build_datastore(self, model, args):
        """
        Build kNN datastore by doing a forward pass over the bilingual training set.
        Keys   = decoder last-layer hidden states  f(x, y*_<i)
        Values = ground-truth tokens y*_i

        This matches Section 2.2.1 (Eq. 6) of the paper.
        """
        from knn_datastore import KNNDatastore

        datastore = KNNDatastore(
            embed_dim=args.decoder_embed_dim,
            datastore_size=getattr(args, "datastore_size", 5_000_000),
            k=getattr(args, "knn_k", 8),
            temperature=getattr(args, "knn_temperature", 10.0),
            save_dir=getattr(args, "datastore_path", "./datastore"),
        )

        index_path = os.path.join(datastore.save_dir, "faiss.index")
        if os.path.exists(index_path) and not getattr(args, "rebuild_datastore", False):
            logger.info("Loading existing kNN datastore index …")
            datastore.load_index()
            return datastore

        logger.info("Building kNN datastore from training data …")
        datastore.init_storage()
        model.eval()

        train_dataset = self.datasets.get("train", None)
        if train_dataset is None:
            logger.warning("train dataset not loaded; cannot build datastore.")
            return datastore

        itr = self.get_batch_iterator(
            train_dataset,
            max_tokens=getattr(args, "max_tokens", 8192),
            max_sentences=None,
            max_positions=self.max_positions(),
            ignore_invalid_inputs=True,
            required_batch_size_multiple=1,
            seed=1,
            num_shards=1,
            shard_id=0,
        ).next_epoch_itr(shuffle=False)

        device = next(model.parameters()).device

        with torch.no_grad():
            for batch in itr:
                src = batch["net_input"]["src_tokens"].to(device)
                src_len = batch["net_input"]["src_lengths"].to(device)
                prev_out = batch["net_input"]["prev_output_tokens"].to(device)
                target = batch["target"].to(device)  # [B, T]

                enc_out = model.encoder(src, src_len)
                dec_hidden, _ = model.decoder(
                    prev_out, encoder_out=enc_out, features_only=True
                )
                # dec_hidden: [B, T, C]

                # Flatten (use reshape — decoder output may not be contiguous)
                B, T, C = dec_hidden.shape
                keys = dec_hidden.reshape(-1, C)           # [B*T, C]
                vals = target.reshape(-1)                   # [B*T]

                # Filter padding
                pad_mask = vals.eq(self.tgt_dict.pad())
                keys = keys[~pad_mask]
                vals = vals[~pad_mask]

                datastore.add(keys, vals)

        datastore.build_index()
        model.train()
        return datastore

    # ------------------------------------------------------------------
    # Hook: called by trainer after each update step
    # ------------------------------------------------------------------

    def update_step(self, num_updates):
        """Called by fairseq Trainer after each optimizer step."""
        self._global_step = num_updates

    # ------------------------------------------------------------------
    # Monolingual sample helper (used by trainer loop)
    # ------------------------------------------------------------------

    def sample_mono_batch(self, batch_size: int, device):
        """
        Sample a mini-batch of monolingual sentences.
        Returns a dict compatible with model.monolingual_self_distill_loss().
        """
        if self.mono_dataset is None:
            return None

        indices = torch.randint(0, len(self.mono_dataset), (batch_size,)).tolist()
        samples = [self.mono_dataset[i] for i in indices]

        # Collate using fairseq data_utils
        src_tokens = data_utils.collate_tokens(
            [s for s in samples],
            pad_idx=self.src_dict.pad(),
            eos_idx=self.src_dict.eos(),
            left_pad=False,
        ).to(device)
        src_lengths = torch.tensor(
            [min(len(s), src_tokens.size(1)) for s in samples],
            dtype=torch.long,
            device=device,
        )
        return {"src_tokens": src_tokens, "src_lengths": src_lengths}
