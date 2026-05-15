"""
DKD Criterion — combines all three loss terms:

  L = L_CE  +  α * L_kNN-KD  +  β(e) * L_con

where:
  L_CE       = standard cross-entropy with ground truth        (Eq. 4)
  L_kNN-KD   = cross-entropy with kNN teacher distribution     (Eq. 8)
  L_con      = KL divergence between teacher/student decoders  (Eq. 15)
  β(e)       = sigmoid schedule                                (Eq. 17)

Registered as fairseq criterion "dkd_criterion".
"""

import math
import torch
import torch.nn.functional as F

from fairseq import metrics, utils
from fairseq.criterions import FairseqCriterion, register_criterion
from fairseq.criterions.label_smoothed_cross_entropy import (
    label_smoothed_nll_loss,
)


@register_criterion("dkd_criterion")
class DKDCriterion(FairseqCriterion):

    def __init__(self, task, args):
        super().__init__(task)
        self.args = args
        self.eps = getattr(args, "label_smoothing", 0.1)
        self.alpha = getattr(args, "kd_alpha", 1.0)
        self.mu = getattr(args, "consistency_mu", 0.5)
        self.gamma = getattr(args, "consistency_gamma", 40.0)
        self.word_dropout_prob = getattr(args, "word_dropout_prob", 0.1)
        self.self_distill_loss = getattr(args, "self_distill_loss", "kl")

        # kNN datastore — injected externally after build
        self.datastore = None
        self.current_epoch = 0

    @staticmethod
    def add_args(parser):
        parser.add_argument(
            "--label-smoothing",
            type=float,
            default=0.1,
            help="Label smoothing epsilon",
        )

    # ------------------------------------------------------------------
    # β sigmoid schedule  (Eq. 17)
    # ------------------------------------------------------------------

    def _consistency_weight(self) -> float:
        e = self.current_epoch
        return self.mu / (1.0 + math.exp(-(e - self.gamma / 2.0)))

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, model, sample, reduce=True):
        """
        sample["net_input"]  — bilingual batch (standard fairseq format)
        sample["mono_input"] — monolingual batch (optional, same format without target)

        Returns: (loss, sample_size, logging_output)
        """
        # ---- Standard CE forward pass ----
        net_input = sample["net_input"]
        src_tokens = net_input["src_tokens"]
        src_lengths = net_input["src_lengths"]
        prev_output_tokens = net_input["prev_output_tokens"]

        # Student encoder-decoder forward, collecting decoder hidden states
        encoder_out = model.encoder(src_tokens, src_lengths)
        decoder_out, extra = model.decoder(
            prev_output_tokens,
            encoder_out=encoder_out,
            features_only=False,
            return_all_hiddens=True,
        )
        # decoder_out: [B, T, V]

        # Label-smoothed CE loss
        lprobs = model.get_normalized_probs(
            (decoder_out, extra), log_probs=True
        )  # [B, T, V]
        lprobs = lprobs.view(-1, lprobs.size(-1))  # [B*T, V]
        target = model.get_targets(sample, (decoder_out, extra)).view(-1)

        loss_ce, nll_loss = label_smoothed_nll_loss(
            lprobs,
            target,
            self.eps,
            ignore_index=self.padding_idx,
            reduce=reduce,
        )

        total_loss = loss_ce
        log = {
            "loss_ce": loss_ce.item(),
            "nll_loss": nll_loss.item(),
        }

        # ---- kNN-KD Loss (Eq. 8) ----
        knn_loss = torch.tensor(0.0, device=src_tokens.device)
        if self.datastore is not None:
            # Extract decoder last-layer hidden states for kNN query
            # extra["inner_states"] is a list of [B, T, C] tensors
            if "inner_states" in extra and extra["inner_states"]:
                decoder_hidden = extra["inner_states"][-1]  # [B, T, C]
            else:
                # Fall back: rerun with features_only to get hidden states
                with torch.no_grad():
                    decoder_hidden, _ = model.decoder(
                        prev_output_tokens,
                        encoder_out=encoder_out,
                        features_only=True,
                    )

            # Flatten to [B*T, C]
            B, T, C = decoder_hidden.shape
            queries = decoder_hidden.view(-1, C).detach()

            pad_mask = target.eq(self.padding_idx)  # [B*T]

            knn_loss = self.datastore.knn_kd_loss(
                queries=queries,
                model_log_probs=lprobs,
                vocab_size=lprobs.size(-1),
                pad_mask=pad_mask,
            )
            total_loss = total_loss + self.alpha * knn_loss
            log["loss_knn_kd"] = knn_loss.item()

        # ---- Consistency Loss for Bilingual Data (Eq. 15) ----
        beta = self._consistency_weight()
        consistency_loss = torch.tensor(0.0, device=src_tokens.device)
        if beta > 1e-6:
            # Apply different word-dropout noise to student and teacher inputs
            src_s, len_s = model.apply_word_dropout(
                src_tokens, src_lengths, p=self.word_dropout_prob
            )
            src_t, len_t = model.apply_word_dropout(
                src_tokens, src_lengths, p=self.word_dropout_prob
            )
            consistency_loss = model.bilingual_consistency_loss(
                src_tokens_s=src_s,
                src_lengths_s=len_s,
                src_tokens_t=src_t,
                src_lengths_t=len_t,
                prev_output_tokens=prev_output_tokens,
            )
            total_loss = total_loss + beta * consistency_loss
            log["loss_consistency"] = consistency_loss.item()
            log["beta"] = beta

        # ---- Self-Distillation Loss for Monolingual Data (Section 3.1) ----
        mono_loss = torch.tensor(0.0, device=src_tokens.device)
        if "mono_input" in sample and sample["mono_input"] is not None:
            mono_src = sample["mono_input"]["src_tokens"]
            mono_len = sample["mono_input"]["src_lengths"]
            mono_loss = model.monolingual_self_distill_loss(mono_src, mono_len)
            # Paper adds mono loss to total (treated as additional regularization)
            total_loss = total_loss + mono_loss
            log["loss_mono_self_distill"] = mono_loss.item()

        # ---- Sample size for normalisation ----
        sample_size = (
            sample["target"].size(0)
            if getattr(self.args, "sentence_avg", False)
            else sample["ntokens"]
        )

        log["loss"] = total_loss.item()
        log["ntokens"] = sample["ntokens"]
        log["nsentences"] = sample["target"].size(0)
        log["sample_size"] = sample_size

        return total_loss, sample_size, log

    @classmethod
    def reduce_metrics(cls, logging_outputs):
        loss_sum = sum(o.get("loss", 0) for o in logging_outputs)
        nll_sum = sum(o.get("nll_loss", 0) for o in logging_outputs)
        sample_size = sum(o.get("sample_size", 0) for o in logging_outputs)

        metrics.log_scalar("loss", loss_sum / sample_size / math.log(2), sample_size, round=3)
        metrics.log_scalar("nll_loss", nll_sum / sample_size / math.log(2), sample_size, round=3)
        metrics.log_derived("ppl", lambda m: utils.get_perplexity(m["nll_loss"].avg))

        for key in ["loss_ce", "loss_knn_kd", "loss_consistency", "loss_mono_self_distill"]:
            val = sum(o.get(key, 0) for o in logging_outputs)
            if val > 0:
                metrics.log_scalar(key, val / sample_size, sample_size, round=5)

    @staticmethod
    def logging_outputs_can_be_summed() -> bool:
        return True
