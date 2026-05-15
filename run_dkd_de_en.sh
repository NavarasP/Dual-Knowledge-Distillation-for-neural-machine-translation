#!/usr/bin/env bash
# =============================================================================
# DKD Full Training + Evaluation Script  (IWSLT'14 De-En)
# =============================================================================
# Reproduces Table 3 of the paper (target: 36.68 BLEU on De-En).
#
# Prerequisites:
#   1. Run scripts/prepare_iwslt14.sh first
#   2. pip install fairseq faiss-gpu (or faiss-cpu) sacrebleu
#
# Usage:
#   bash scripts/run_dkd_de_en.sh [--gpus 4] [--rebuild-datastore]
# =============================================================================

set -e

# ---- Config ----
DATA_BIN="data-bin/iwslt14.tokenized.de-en"
MONO_BIN="data-bin/mono"
DATASTORE_PATH="datastore/iwslt14_de_en"
CKPT_DIR="checkpoints/dkd_iwslt14_de_en"
RESULTS_DIR="results/dkd_iwslt14_de_en"
NUM_GPUS="${NUM_GPUS:-4}"
REBUILD_DS="${REBUILD_DS:-false}"

mkdir -p "$CKPT_DIR" "$RESULTS_DIR" "$DATASTORE_PATH"

echo "================================================"
echo " DKD Training: IWSLT'14 De→En"
echo " GPUs: $NUM_GPUS | Data: $DATA_BIN"
echo "================================================"

# ---- Distributed training command ----
if [ "$NUM_GPUS" -gt 1 ]; then
    TRAIN_PREFIX="python -m torch.distributed.launch --nproc_per_node=$NUM_GPUS"
else
    TRAIN_PREFIX="python"
fi

REBUILD_FLAG=""
[ "$REBUILD_DS" = "true" ] && REBUILD_FLAG="--rebuild-datastore"

# ---- Step 1: Train DKD model ----
echo ""
echo "[Step 1/3] Training DKD model ..."
echo ""

$TRAIN_PREFIX dkd_nmt/train_dkd.py "$DATA_BIN" \
    --task dkd_translation \
    --arch dkd_transformer_iwslt_de_en \
    --criterion dkd_criterion \
    --source-lang de \
    --target-lang en \
    \
    --mono-data "$MONO_BIN" \
    --datastore-path "$DATASTORE_PATH" \
    --datastore-size 5000000 \
    --knn-k 8 \
    --knn-temperature 10.0 \
    $REBUILD_FLAG \
    \
    --kd-alpha 1.0 \
    --consistency-mu 0.5 \
    --consistency-gamma 40 \
    --word-dropout-prob 0.1 \
    --ema-momentum-start 0.996 \
    --ema-momentum-end 1.0 \
    --self-distill-loss kl \
    \
    --label-smoothing 0.1 \
    --dropout 0.3 \
    --attention-dropout 0.0 \
    --activation-dropout 0.0 \
    --weight-decay 0.0 \
    \
    --optimizer adam \
    --adam-betas '(0.9, 0.98)' \
    --lr 5e-4 \
    --lr-scheduler inverse_sqrt \
    --warmup-updates 4000 \
    --warmup-init-lr 1e-7 \
    --min-lr 1e-9 \
    \
    --max-tokens 8192 \
    --update-freq $((4 / $NUM_GPUS)) \
    --max-update 100000 \
    --total-train-steps 100000 \
    \
    --save-dir "$CKPT_DIR" \
    --save-interval-updates 5000 \
    --keep-interval-updates 5 \
    --no-epoch-checkpoints \
    \
    --log-interval 100 \
    --num-workers 4 \
    --seed 1 \
    2>&1 | tee "$RESULTS_DIR/train.log"

echo ""
echo "[Step 1/3] Training complete. Checkpoints saved to: $CKPT_DIR"

# ---- Step 2: Average last 5 checkpoints ----
echo ""
echo "[Step 2/3] Averaging last 5 checkpoints ..."

python -c "
import os, torch, glob

ckpt_dir = '$CKPT_DIR'
ckpts = sorted(glob.glob(os.path.join(ckpt_dir, 'checkpoint_step*.pt')))[-5:]
print(f'Averaging {len(ckpts)} checkpoints:')
for c in ckpts:
    print(f'  {c}')

avg_state = None
for ckpt_path in ckpts:
    state = torch.load(ckpt_path, map_location='cpu')['model']
    if avg_state is None:
        avg_state = {k: v.float() for k, v in state.items()}
    else:
        for k in avg_state:
            avg_state[k] += state[k].float()

for k in avg_state:
    avg_state[k] /= len(ckpts)

out = os.path.join(ckpt_dir, 'checkpoint_avg5.pt')
first = torch.load(ckpts[0], map_location='cpu')
first['model'] = avg_state
torch.save(first, out)
print(f'Saved averaged checkpoint: {out}')
"

# ---- Step 3: Generate & evaluate ----
echo ""
echo "[Step 3/3] Generating translations and computing BLEU ..."

fairseq-generate "$DATA_BIN" \
    --task dkd_translation \
    --source-lang de \
    --target-lang en \
    --path "$CKPT_DIR/checkpoint_avg5.pt" \
    --batch-size 128 \
    --beam 5 \
    --lenpen 1.0 \
    --remove-bpe \
    --quiet \
    > "$RESULTS_DIR/generate.out"

# Extract BLEU from fairseq output
BLEU=$(grep "^BLEU" "$RESULTS_DIR/generate.out" | tail -1)
echo ""
echo "================================================"
echo " RESULTS  (IWSLT'14 De→En)"
echo " $BLEU"
echo " (Paper target: 36.68 BLEU)"
echo "================================================"

# Also compute with sacrebleu for reproducibility
grep "^H-" "$RESULTS_DIR/generate.out" | \
    cut -f3 | \
    sacrebleu "$DATA_BIN/test.en" \
    > "$RESULTS_DIR/sacrebleu.out" 2>&1 || true

echo ""
echo "All results saved to: $RESULTS_DIR/"
