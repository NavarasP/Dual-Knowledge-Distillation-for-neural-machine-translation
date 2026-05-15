# PPT Content: Dual Knowledge Distillation for Neural Machine Translation

**Paper:** Wan, Y., Zhang, W., Li, Z., Zhang, H., Li, Y. (2024). *Dual Knowledge Distillation for neural machine translation.* Computer Speech & Language, 84, 101583.

---

## Slide 1 — Title Slide
**Title:** Dual Knowledge Distillation for Neural Machine Translation (DKD)

**Subtitle:** A Semi-Supervised Framework Combining Self-Distillation and kNN Knowledge Distillation

**Authors:** Yuxian Wan, Wenlin Zhang, Zhen Li, Hao Zhang, Yanxia Li
**Affiliation:** University of Information Engineering, Zhengzhou, China
**Published in:** Computer Speech & Language 84 (2024) — Elsevier

**Presented by:** [Your Name]
**Date:** [Presentation Date]

---

## Slide 2 — Outline
- Introduction & Motivation
- Background: Knowledge Distillation & kNN-KD
- Proposed Method: Dual Knowledge Distillation (DKD)
  - Online Self-Distillation for Monolingual Data
  - Non-parametric KD for Bilingual Data
- Experimental Setup
- Results: Standard, Multi-Domain, Low-Resource
- Analysis & Ablation Studies
- Conclusion

---

## Slide 3 — Introduction
**Problem:**
- Neural Machine Translation (NMT) requires **large bilingual data** for high performance.
- Many languages and domains suffer from **low-resource bilingual data**.
- Monolingual data is **abundant but underutilized** in classical KD.

**Goal:**
- Make better use of **both monolingual and limited bilingual data** in a unified KD framework.

---

## Slide 4 — Motivation
- **Knowledge Distillation (KD):** Transfers knowledge from a complex Teacher to a smaller Student model — but still needs lots of bilingual data.
- **kNN-KD (Yang et al., 2022):** Mines bilingual knowledge with smaller bilingual data via key–value retrieval — but ignores monolingual data.
- **Self-supervised learning:** Effective for monolingual data (BERT, unsupervised NMT) — not yet integrated with kNN-KD.

**Key Insight:** Combine self-distillation (monolingual) + kNN-KD (bilingual) into one online framework.

---

## Slide 5 — Main Contributions
1. **DKD Framework:** Online training on **mixed monolingual + bilingual** data via combined self-distillation and non-parametric KD.
2. **Self-Distillation for Monolingual Data:** Uses encoder feature comparison (no target sentence required).
3. **Consistency Regularization** for supervised bilingual training — constrains the solution space, reduces overfitting.
4. **Extensive Validation:** Standard, multi-domain, and low-resource datasets — consistent improvements over SOTA baselines including kNN-KD.

---

## Slide 6 — Background: Classical Knowledge Distillation
- Teacher model softens output via temperature τ:
  - p_t(y_i|x, y_<i) = exp(z^t_i/τ) / Σ exp(z^t_w/τ)
- Student model trained with KL/CE between p_s and p_t.
- **Total loss:**  L = L_CE + α·L_KD
- **Limitation:** Teacher is fixed pre-trained; needs large bilingual corpora.

*(Insert Fig. 1 — Classical KD diagram: Teacher + Student → KL Loss)*

---

## Slide 7 — Background: kNN-KD (Yang et al., 2022)
**Four steps:**
1. **Datastore Building** — Build (key, value) pairs from pretrained MT model: key = f(x, y*_<i), value = y_i.
2. **kNN Search** — Retrieve k nearest neighbors via l₂ distance over the datastore.
3. **kNN as Teacher** — Use kNN distribution to guide student via KD objective L_kNN-KD.
4. **Decoding** — Standard Seq2Seq.

**Pros:** Effective for limited bilingual data.
**Cons:** Does **not** exploit monolingual data.

*(Insert Fig. 2 — kNN-KD pipeline)*

---

## Slide 8 — Proposed Method: DKD Overview
**Two-pronged distillation:**

| Data Type | Method | Loss |
|-----------|--------|------|
| Monolingual | Online Self-Distillation (encoder features, EMA teacher) | L_KL (KL Divergence) |
| Bilingual | kNN-KD + Self-Distillation (consistency regularization) | L_CE + α·L_kNN-KD + β·L_con |

**Key idea:** Teacher is **not fixed** — updated dynamically via Exponential Moving Average (EMA) of student weights.

*(Insert Fig. 3 — DKD architecture: (a) Monolingual self-distillation, (b) Bilingual non-parametric KD)*

---

## Slide 9 — Online Self-Distillation for Monolingual Data
- Both **Student Encoder** g_θs and **Teacher Encoder** g_θt receive the same source sentence.
- Teacher params updated via **EMA**:
  - θ_t ← λ·θ_t + (1 − λ)·θ_s
  - λ follows a **cosine schedule** from 0.996 → 1.0 (smooth teacher updates).
- Encoder outputs → Softmax → Probability distributions p_s(x), p_t(x).
- **Self-distillation loss:** L_KL = Σ D_KL(p_t,i(x) ‖ p_s,i(x))
- Alternative losses also tested: MSE, MAE.

---

## Slide 10 — Non-Parametric KD for Bilingual Data
**Components:**
1. **kNN-KD Loss** — Cross-entropy between kNN distribution and student output.
2. **Consistency Regularization (L_con)** — Self-distillation at the decoder level:
   - Add noise to inputs of teacher (x_t) and student (x_s) — random word drop, p_wd = 0.1.
   - Force consistent output distributions between teacher & student decoders.
   - L_con = Σ D_KL(p_t(y_i|x_t,y_<i) ‖ p_s(y_i|x_s,y_<i))
3. **Cross-Entropy** with ground truth target.

**Total loss:** L = L_CE + α·L_kNN-KD + β·L_con

---

## Slide 11 — Dynamic Weight β
- Early training: teacher is inaccurate → small β to avoid local optima.
- Late training: teacher is stable → larger β.
- **Sigmoid schedule (chosen best):**
  - β = μ · [1 / (1 + exp(−e − γ/2))]
- Hyperparameters: μ = 0.5, γ = 40.
- Compared sigmoid, cosine, linear, step-equation — **sigmoid wins**.

*(Insert Fig. 4 — Four β scheduling curves)*

---

## Slide 12 — Datasets
| Dataset | Train | Valid | Test | Monolingual |
|---------|-------|-------|------|-------------|
| **Standard** De-En (IWSLT'14) | 160k | 7283 | 6750 | 2M |
| **Standard** En-Vi (IWSLT'15) | 133k | 1553 | 1268 | 2M |
| **Domains** Medical | 17k | 2000 | 2000 | 1M |
| **Domains** Koran | 248k | 2000 | 2000 | 1M |
| **Domains** Law | 467k | 2000 | 2000 | 1M |
| **Low-resource** De-En | 50k | 2000 | 2000 | 1M |
| **Low-resource** En-Vi | 50k | 1553 | 1268 | 1M |

Monolingual data from **News Crawl**.

---

## Slide 13 — Experimental Setup
- **Toolkit:** fairseq + faiss (for kNN retrieval).
- **Architecture:** Transformer
  - Standard / low-resource: 6-layer enc/dec, 256 emb, 4 heads, 1024 FFN
  - Multi-domain: 6-layer enc/dec, 1024 emb, 8 heads, 8192 FFN
- **Optimizer:** Adam (β₁=0.9, β₂=0.98), lr=5e-4, inverse_sqrt scheduler.
- **Hardware:** 4× NVIDIA V100 GPUs.
- **Evaluation:** Case-insensitive BLEU (multi-bleu.perl) + SacreBLEU.
- **Baselines:** Word-KD, Seq-KD, BERT-KD, Selective-KD, kNN-KD, Transformer.

---

## Slide 14 — Results: Standard Datasets
**Table 3 — BLEU on IWSLT'14 De-En and IWSLT'15 En-Vi**

| Model | De-En | En-Vi |
|-------|-------|-------|
| Transformer | 34.11 | 30.76 |
| Word-KD | 34.26 | 30.98 |
| Seq-KD | 34.60 | 31.20 |
| BERT-KD | 35.63 | 31.51 |
| Selective-KD | 34.38 | 31.48 |
| kNN-KD | 36.30 | 32.27 |
| kNN-KD + Consistency | 36.40 | 32.41 |
| **DKD (Ours)** | **36.68** | **32.63** |

- **+2.57 / +1.87 BLEU** over Transformer
- **+0.38 / +0.36 BLEU** over kNN-KD

---

## Slide 15 — Results: Multi-Domain Datasets
**Table 4 — Domain-Specific BLEU**

| Model | Medical | Koran | Law |
|-------|---------|-------|-----|
| kNN-KD | 56.50 | 24.86 | 61.89 |
| **DKD** | **56.93** | **25.97** | **62.43** |

- Average improvement **+0.43 to +1.11 BLEU** across all three domains.
- In-domain monolingual data helps the model adapt better.

---

## Slide 16 — Results: Low-Resource Datasets
**Table 5 — Low-Resource (50k bilingual pairs)**

| Model | De-En | En-Vi |
|-------|-------|-------|
| Transformer | 29.46 | 21.32 |
| kNN-KD | 29.61 | 21.30 |
| **DKD** | **31.77** | **23.94** |

- DKD shows **biggest gains** in low-resource setting.
- Avg **+2.4 / +2.47 BLEU** over Transformer and kNN-KD.
- Validates monolingual knowledge mining for resource-scarce languages.

---

## Slide 17 — Ablation Study
**Table 6 — Component contribution (IWSLT'14 De-En)**

| Configuration | BLEU |
|--------------|------|
| **Full DKD** | **36.68** |
| − kNN-KD | 35.98 (−0.70) |
| − Consistency Regularization | 36.57 (−0.11) |
| − Self-Distillation | 36.40 (−0.28) |
| − Noise Model | 36.49 (−0.19) |

**Conclusion:** Every component contributes; kNN-KD has the largest impact, but self-distillation (monolingual) gives clear additive benefit.

---

## Slide 18 — Hyperparameter Analysis
- **β function** (Table 7):
  - Sigmoid: **36.68** ← best
  - Cosine: 36.41 | Linear: 36.08 | Step-Equation: 36.13
- **Optimal hyperparameters:** μ = 0.5, γ = 40.
- **Loss function for self-distillation (Table 8):**
  - KL Divergence: **36.68** ← best
  - MSE: 36.56 | MAE: 36.49

*(Insert Fig. 5 — BLEU vs μ and γ curves)*

---

## Slide 19 — Hallucination Analysis
**Table 9 — # of hallucinations under input perturbation**

| Model | 50 subwords | 100 subwords |
|-------|-------------|--------------|
| Transformer | 24 | 47 |
| kNN-KD | 17 | 33 |
| Student (DKD) | 14 | 28 |
| **Teacher (DKD)** | **13** | **26** |

- Student hallucinations drop ~**40%**, teacher ~**45%** vs Transformer.
- DKD is **more input-content-focused** and **interference-resistant**.

---

## Slide 20 — Computation Overhead
- Training time on IWSLT De-En (4× V100):
  - Supervised Transformer: **20 h**
  - kNN-KD: **20 h**
  - **DKD: 25 h (~25% longer)**
- Cost driven by maintaining two models (Teacher + Student) and double forward passes.
- **Future work:** reduce DKD computation cost.

---

## Slide 21 — Conclusion
- **DKD = Online self-distillation (monolingual) + Non-parametric kNN-KD with consistency regularization (bilingual).**
- Effective at mining **both monolingual and bilingual knowledge**.
- Consistent improvements across:
  - Standard datasets (+0.38 / +0.36 BLEU vs kNN-KD)
  - Multi-domain (+0.43 to +1.11 BLEU)
  - Low-resource (+2.16 to +2.64 BLEU vs kNN-KD)
- **Flexible** — applicable to most mainstream KD frameworks.
- **Limitation:** ~25% additional training cost.

---

## Slide 22 — Strengths & Limitations
**Strengths**
- Unified framework for mono + bilingual data.
- Particularly strong in **low-resource** settings.
- Reduces hallucinations (more robust).
- Plug-and-play with existing KD methods.

**Limitations**
- Higher training cost (~25%).
- Two models in memory during training.
- Quality depends on EMA decay schedule tuning.

---

## Slide 23 — Future Directions
- Reduce DKD computational overhead (e.g., lighter teacher, periodic EMA).
- Extend DKD to other Seq2Seq tasks (summarization, dialogue, ASR).
- Combine with **larger-scale pretrained models** (mBART, NLLB).
- Investigate effect of monolingual data quality and domain mismatch.

---

## Slide 24 — References (Key)
- Hinton et al., 2015 — *Distilling Knowledge in a Neural Network*
- Vaswani et al., 2017 — *Attention is All You Need*
- Yang et al., 2022 — *Nearest Neighbor Knowledge Distillation for NMT* (NAACL)
- Khandelwal et al., 2020 — *Nearest Neighbor Machine Translation*
- Tarvainen & Valpola, 2017 — *Mean Teachers* (EMA)
- He et al., 2020 — *Momentum Contrast* (MoCo)
- Zhao et al., 2022 — *Decoupled Knowledge Distillation* (CVPR)
- Grill et al., 2020 — *BYOL*

---

## Slide 25 — Q & A
**Thank You!**

Questions?

*Paper DOI:* https://doi.org/10.1016/j.csl.2023.101583
