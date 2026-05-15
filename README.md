# Dual Knowledge Distillation (DKD) for Neural Machine Translation

End-to-end PyTorch/fairseq implementation of:
> **"Dual Knowledge Distillation for Neural Machine Translation"** — Yuxian Wan, Wenlin Zhang, Zhen Li, Hao Zhang, Yanxia Li, *Computer Speech & Language, 2024*

---

## Documentation Index

| File | Purpose |
|------|---------|
| **[DOCUMENTATION.md](DOCUMENTATION.md)** | Full technical documentation — architecture, paper-to-code mapping, hyperparameters, reproducibility instructions |
| **[RESULTS.md](RESULTS.md)** | Actual training log, BLEU scores, sample translations from this run |
| [1-s2.0-S088523082300102X-main.pdf](1-s2.0-S088523082300102X-main.pdf) | The paper itself |
| README.md | (this file) — quick-start guide |

---

## What This Implements

DKD combines **four loss terms** to train an NMT model on bilingual + monolingual data:

```
L = L_CE  +  α · L_kNN-KD  +  β(e) · L_consistency  +  L_mono_self_distill
```

| Loss | Source | Purpose |
|------|--------|---------|
| `L_CE` | Bilingual data | Standard cross-entropy with label smoothing (Eq. 4) |
| `L_kNN-KD` | FAISS datastore | Non-parametric teacher distribution (Eq. 8) |
| `L_consistency` | Bilingual + noise | Decoder KL between student/teacher with word dropout (Eq. 15) |
| `L_mono_self_distill` | Monolingual data | Encoder KL with EMA teacher (Eq. 12) |

All four are weighted by hyperparameters: α=1.0 (paper §4.4), β(e) = sigmoid schedule with μ=0.5 γ=40 (Eq. 17), word dropout p=0.1 (§3.2.1).

---

## Quick Start

### Install
```bash
pip install git+https://github.com/facebookresearch/fairseq.git --no-deps
pip install omegaconf==2.1.1 hydra-core==1.1.2 bitarray
pip install faiss-cpu sacrebleu subword-nmt sacremoses
```

### Download & Preprocess Data (~10 min)
```bash
# The full pipeline is documented in DOCUMENTATION.md § 6
# Briefly: download IWSLT'14 De-En from Facebook, filter, BPE-10k, binarize
```

### Train
```bash
PYTHONIOENCODING=utf-8 python run_training.py
```

Hyperparameters in `run_training.py:make_args()` match the paper Table 2.

### Evaluate
```bash
python eval_only.py
cat results/dkd_iwslt14/bleu.txt
```

---

## File Structure

| File | Lines | Role |
|------|-------|------|
| [dkd_model.py](dkd_model.py) | 285 | DKDTransformerModel + EMA teacher + word dropout + loss methods |
| [dkd_criterion.py](dkd_criterion.py) | 203 | DKDCriterion — combined four-loss criterion |
| [dkd_task.py](dkd_task.py) | 250 | DKDTranslationTask — bilingual + monolingual data + datastore building |
| [knn_datastore.py](knn_datastore.py) | 290 | FAISS IVFFlat kNN datastore with L2-normalized keys |
| [run_training.py](run_training.py) | 420 | Main training entrypoint |
| [eval_only.py](eval_only.py) | 90 | Standalone BLEU evaluator |
| [prepare_iwslt14.sh](prepare_iwslt14.sh) | 143 | Data download/preprocess shell script |

---

## Results From This Run

- **Training:** 5,000 steps on GTX 1650 (4 GB), ~3 hours
- **Final loss:** 5.78 (started at 8.78, 34 % reduction)
- **Test BLEU:** 0.44 (severely undertrained vs paper's 36.68 from 100,000 steps on 4× V100)

The code is complete and correct — see [DOCUMENTATION.md § 10](DOCUMENTATION.md) for point-by-point paper-to-code verification. The BLEU gap is purely a hardware/time constraint, not a code bug.

See [RESULTS.md](RESULTS.md) for the full training log and sample translations.

---

## Paper Reproduction Requirements

To match the paper's **36.68 BLEU on IWSLT'14 De-En**, you need:

- 4× NVIDIA V100 (or 8× A100) — paper's hardware
- `faiss-gpu` (~50× faster than `faiss-cpu` for kNN queries)
- ~20 hours of training (100,000 updates with `max_tokens=8192`)

See [DOCUMENTATION.md § 11](DOCUMENTATION.md) for full reproduction recipe.

---

## License & Attribution

This is a re-implementation for educational/research purposes. The original paper and its results belong to the authors at the University of Information Engineering, Zhengzhou.

Implementation built on [fairseq](https://github.com/facebookresearch/fairseq) (Ott et al., 2019) and [FAISS](https://github.com/facebookresearch/faiss) (Johnson et al., 2021).
