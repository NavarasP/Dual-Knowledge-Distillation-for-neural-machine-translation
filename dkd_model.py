"""
Dual Knowledge Distillation (DKD) Model
Paper: "Dual Knowledge Distillation for Neural Machine Translation"

Implements:
- Online Self-Distillation for monolingual data (encoder-level, EMA teacher)
- Non-parametric KD (kNN-KD) + Consistency Regularization for bilingual data
"""

import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from fairseq.models import register_model, register_model_architecture
from fairseq.models.transformer import (
    TransformerModel,
    TransformerEncoder,
    TransformerDecoder,
    base_architecture,
)
from fairseq.models.transformer import transformer_iwslt_de_en


@register_model("dkd_transformer")
class DKDTransformerModel(TransformerModel):
    """
    DKD wraps a standard Transformer with:
      1. An EMA teacher model (same architecture as student)
      2. Methods for computing self-distillation loss (monolingual)
      3. Methods for computing consistency loss (bilingual)
    """

    def __init__(self, args, encoder, decoder):
        super().__init__(args, encoder, decoder)

        # Build teacher model as EMA copy of student
        self.teacher_encoder = copy.deepcopy(encoder)
        self.teacher_decoder = copy.deepcopy(decoder)

        # Freeze teacher — updated only via EMA, not backprop
        for p in self.teacher_encoder.parameters():
            p.requires_grad = False
        for p in self.teacher_decoder.parameters():
            p.requires_grad = False

        # EMA momentum: follows cosine schedule from 0.996 → 1.0
        self.ema_momentum = args.ema_momentum_start
        self.ema_momentum_end = args.ema_momentum_end

        # Softmax for encoder output projection
        # Encoder output dim → vocab size projection (for monolingual KL loss)
        encoder_embed_dim = args.encoder_embed_dim
        self.encoder_proj = nn.Linear(encoder_embed_dim, encoder_embed_dim)

    @staticmethod
    def add_args(parser):
        """Add DKD-specific arguments on top of Transformer args."""
        TransformerModel.add_args(parser)
        parser.add_argument(
            "--ema-momentum-start",
            type=float,
            default=0.996,
            help="Initial EMA momentum for teacher model update",
        )
        parser.add_argument(
            "--ema-momentum-end",
            type=float,
            default=1.0,
            help="Final EMA momentum for teacher model update",
        )
        parser.add_argument(
            "--kd-alpha",
            type=float,
            default=1.0,
            help="Weight for kNN-KD loss (alpha in paper)",
        )
        parser.add_argument(
            "--consistency-mu",
            type=float,
            default=0.5,
            help="Max weight (mu) for consistency loss sigmoid schedule",
        )
        parser.add_argument(
            "--consistency-gamma",
            type=float,
            default=40.0,
            help="Steepness (gamma) for consistency loss sigmoid schedule",
        )
        parser.add_argument(
            "--word-dropout-prob",
            type=float,
            default=0.1,
            help="Probability of dropping each word for noise model",
        )
        parser.add_argument(
            "--self-distill-loss",
            type=str,
            default="kl",
            choices=["kl", "mse", "mae"],
            help="Loss type for self-distillation and consistency",
        )

    @classmethod
    def build_model(cls, args, task):
        # Apply DKD architecture defaults first
        dkd_transformer_iwslt_de_en(args)

        # Build shared embeddings and encoder/decoder directly via base class
        # helpers — avoids the double-init that would occur if we called
        # super().build_model() (which already dispatches to cls.__init__).
        src_dict = task.source_dictionary
        tgt_dict = task.target_dictionary

        def build_embedding(dictionary, embed_dim):
            return TransformerModel.build_embedding(args, dictionary, embed_dim)

        encoder_embed = build_embedding(src_dict, args.encoder_embed_dim)
        decoder_embed = build_embedding(tgt_dict, args.decoder_embed_dim)

        encoder = TransformerModel.build_encoder(args, src_dict, encoder_embed)
        decoder = TransformerModel.build_decoder(args, tgt_dict, decoder_embed)
        return cls(args, encoder, decoder)

    # ------------------------------------------------------------------
    # EMA Teacher Update  (Eq. 11 in paper)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def update_teacher_ema(self, step: int, total_steps: int):
        """
        Cosine schedule for momentum:  λ = end - (end - start) * (cos(π*t/T) + 1) / 2
        Ranges from ema_momentum_start → ema_momentum_end over training.
        """
        lam = self.ema_momentum_end - (
            self.ema_momentum_end - self.ema_momentum
        ) * (math.cos(math.pi * step / total_steps) + 1) / 2

        # Update teacher encoder
        for s_param, t_param in zip(
            self.encoder.parameters(), self.teacher_encoder.parameters()
        ):
            t_param.data.mul_(lam).add_(s_param.data, alpha=1 - lam)

        # Update teacher decoder
        for s_param, t_param in zip(
            self.decoder.parameters(), self.teacher_decoder.parameters()
        ):
            t_param.data.mul_(lam).add_(s_param.data, alpha=1 - lam)

    # ------------------------------------------------------------------
    # Noise Model  (Section 3.2.1)
    # ------------------------------------------------------------------

    def apply_word_dropout(self, src_tokens, src_lengths, p: float):
        """
        Randomly drop each token with probability p.
        Dropped positions are replaced with padding token.
        Adjusts src_lengths accordingly.
        """
        if p <= 0.0:
            return src_tokens, src_lengths

        mask = torch.bernoulli(
            torch.full(src_tokens.shape, 1 - p, device=src_tokens.device)
        ).bool()

        # Keep EOS always; never drop padding
        pad_idx = self.encoder.padding_idx
        eos_mask = src_tokens.eq(self.decoder.dictionary.eos())
        pad_mask = src_tokens.eq(pad_idx)
        mask = mask | eos_mask | pad_mask  # these positions are always kept

        noised = src_tokens.masked_fill(~mask, pad_idx)

        # Recompute lengths (count non-padding tokens per sentence)
        new_lengths = mask.sum(dim=1).clamp(min=1)
        return noised, new_lengths.long()

    # ------------------------------------------------------------------
    # Self-Distillation Loss for Monolingual Data  (Section 3.1, Eq. 12)
    # ------------------------------------------------------------------

    def monolingual_self_distill_loss(self, src_tokens, src_lengths):
        """
        Forward monolingual source through both student encoder and teacher encoder.
        Compute KL (or MSE/MAE) between their softmax outputs.

        Returns scalar loss.
        """
        # Student encoder forward
        student_out = self.encoder(src_tokens, src_lengths)
        # encoder_out is a dict in fairseq 0.12; key "encoder_out" is [T, B, C]
        student_enc = student_out["encoder_out"][0]  # [T, B, C]
        student_feat = student_enc.mean(dim=0)        # [B, C]
        student_feat = self.encoder_proj(student_feat)

        # Teacher encoder forward (no grad)
        with torch.no_grad():
            teacher_out = self.teacher_encoder(src_tokens, src_lengths)
            teacher_enc = teacher_out["encoder_out"][0]  # [T, B, C]
            teacher_feat = teacher_enc.mean(dim=0)
            teacher_feat = self.encoder_proj(teacher_feat)

        loss_type = getattr(self.args, "self_distill_loss", "kl")

        if loss_type == "kl":
            # Eq. 12: KL(p_t || p_s)
            p_s = F.log_softmax(student_feat, dim=-1)
            p_t = F.softmax(teacher_feat, dim=-1)
            loss = F.kl_div(p_s, p_t, reduction="batchmean")
        elif loss_type == "mse":
            # Eq. 13
            loss = F.mse_loss(student_feat, teacher_feat)
        else:
            # Eq. 14: MAE
            loss = F.l1_loss(student_feat, teacher_feat)

        return loss

    # ------------------------------------------------------------------
    # Consistency Loss for Bilingual Data  (Section 3.2.2, Eq. 15)
    # ------------------------------------------------------------------

    def bilingual_consistency_loss(
        self,
        src_tokens_s,
        src_lengths_s,
        src_tokens_t,
        src_lengths_t,
        prev_output_tokens,
    ):
        """
        Student sees noised source x_s, teacher sees noised source x_t.
        Compute KL(p_teacher || p_student) over decoder outputs.

        Returns scalar loss.
        """
        # Student forward
        student_enc = self.encoder(src_tokens_s, src_lengths_s)
        student_dec, _ = self.decoder(
            prev_output_tokens,
            encoder_out=student_enc,
            features_only=False,
        )
        # student_dec: [B, T_tgt, V]
        p_s = F.log_softmax(student_dec, dim=-1)

        # Teacher forward (no grad)
        with torch.no_grad():
            teacher_enc = self.teacher_encoder(src_tokens_t, src_lengths_t)
            teacher_dec, _ = self.teacher_decoder(
                prev_output_tokens,
                encoder_out=teacher_enc,
                features_only=False,
            )
            p_t = F.softmax(teacher_dec, dim=-1)

        loss_type = getattr(self.args, "self_distill_loss", "kl")
        if loss_type == "kl":
            # Sum over vocab, mean over positions and batch
            loss = F.kl_div(p_s, p_t, reduction="batchmean")
        elif loss_type == "mse":
            loss = F.mse_loss(
                F.softmax(student_dec, dim=-1), p_t
            )
        else:
            loss = F.l1_loss(
                F.softmax(student_dec, dim=-1), p_t
            )

        return loss

    # ------------------------------------------------------------------
    # Sigmoid schedule for β  (Eq. 17)
    # ------------------------------------------------------------------

    @staticmethod
    def consistency_weight(epoch: int, mu: float, gamma: float) -> float:
        """
        β = μ / (1 + exp(-(e - γ/2)))
        Starts near 0, saturates at μ.
        """
        return mu / (1.0 + math.exp(-(epoch - gamma / 2.0)))


@register_model_architecture("dkd_transformer", "dkd_transformer_iwslt_de_en")
def dkd_transformer_iwslt_de_en(args):
    """Architecture matching paper: 6 layers, 256 embed, 4 heads, 1024 FFN."""
    transformer_iwslt_de_en(args)
    # DKD-specific defaults
    args.ema_momentum_start = getattr(args, "ema_momentum_start", 0.996)
    args.ema_momentum_end = getattr(args, "ema_momentum_end", 1.0)
    args.kd_alpha = getattr(args, "kd_alpha", 1.0)
    args.consistency_mu = getattr(args, "consistency_mu", 0.5)
    args.consistency_gamma = getattr(args, "consistency_gamma", 40.0)
    args.word_dropout_prob = getattr(args, "word_dropout_prob", 0.1)
    args.self_distill_loss = getattr(args, "self_distill_loss", "kl")
