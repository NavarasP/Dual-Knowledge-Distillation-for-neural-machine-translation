#!/usr/bin/env bash
# =============================================================================
# Data Preparation for IWSLT'14 German-English (DKD paper standard dataset)
# =============================================================================
# Replicates the fairseq IWSLT'14 De-En preprocessing pipeline.
# Run from the repo root:
#   bash scripts/prepare_iwslt14.sh
#
# After this script finishes:
#   data-bin/iwslt14.tokenized.de-en/   ← binarized bilingual data
#   data-raw/mono/                       ← raw monolingual German sentences
#   data-bin/mono/                       ← binarized monolingual data
# =============================================================================

set -e

echo "=========================================="
echo " IWSLT'14 De-En Data Preparation for DKD"
echo "=========================================="

# ---- Paths ----
RAW_DIR="data-raw/iwslt14"
MONO_RAW="data-raw/mono"
MONO_BIN="data-bin/mono"
BIN_DIR="data-bin/iwslt14.tokenized.de-en"
TOOLS_DIR="tools"

SRC=de
TGT=en

mkdir -p "$RAW_DIR" "$MONO_RAW" "$MONO_BIN" "$BIN_DIR" "$TOOLS_DIR"

# ---- Step 1: Download & extract bilingual IWSLT'14 data ----
echo ""
echo "[1/5] Downloading IWSLT'14 bilingual data ..."

# Use the fairseq prepare script (downloads + tokenizes)
if [ ! -f "$RAW_DIR/train.de" ]; then
    # Clone fairseq if not already present (for the prepare script)
    if [ ! -d "$TOOLS_DIR/fairseq" ]; then
        git clone --depth 1 https://github.com/pytorch/fairseq.git "$TOOLS_DIR/fairseq"
    fi
    bash "$TOOLS_DIR/fairseq/examples/translation/prepare-iwslt14.sh"

    # fairseq script outputs to iwslt14.tokenized.de-en/
    mv iwslt14.tokenized.de-en/train.de "$RAW_DIR/train.de"
    mv iwslt14.tokenized.de-en/train.en "$RAW_DIR/train.en"
    mv iwslt14.tokenized.de-en/valid.de "$RAW_DIR/valid.de"
    mv iwslt14.tokenized.de-en/valid.en "$RAW_DIR/valid.en"
    mv iwslt14.tokenized.de-en/test.de  "$RAW_DIR/test.de"
    mv iwslt14.tokenized.de-en/test.en  "$RAW_DIR/test.en"
    rm -rf iwslt14.tokenized.de-en
fi

echo "  Bilingual sentence counts:"
wc -l "$RAW_DIR/train.de" "$RAW_DIR/valid.de" "$RAW_DIR/test.de"

# ---- Step 2: Download monolingual German (News Crawl 2020) ----
echo ""
echo "[2/5] Downloading monolingual German data (News Crawl) ..."

MONO_ARCHIVE="$MONO_RAW/news.2020.de.shuffled.deduped.gz"
if [ ! -f "$MONO_RAW/train.de" ]; then
    if [ ! -f "$MONO_ARCHIVE" ]; then
        wget -q -O "$MONO_ARCHIVE" \
            "https://data.statmt.org/news-crawl/de/news.2020.de.shuffled.deduped.gz"
    fi
    echo "  Extracting and taking first 2M sentences ..."
    zcat "$MONO_ARCHIVE" | head -n 2000000 > "$MONO_RAW/train.de"
fi
echo "  Monolingual sentences: $(wc -l < "$MONO_RAW/train.de")"

# ---- Step 3: Learn/apply BPE ----
echo ""
echo "[3/5] Installing subword-nmt and learning BPE ..."

pip install subword-nmt --quiet

# Learn joint BPE on bilingual data (same as paper)
BPE_CODES="$RAW_DIR/bpe.codes"
BPE_VOCAB="$RAW_DIR/vocab.de-en"

if [ ! -f "$BPE_CODES" ]; then
    cat "$RAW_DIR/train.de" "$RAW_DIR/train.en" | \
        subword-nmt learn-bpe -s 10000 -o "$BPE_CODES"
fi

for SPLIT in train valid test; do
    for LANG in de en; do
        OUT="$RAW_DIR/${SPLIT}.bpe.${LANG}"
        if [ ! -f "$OUT" ]; then
            subword-nmt apply-bpe -c "$BPE_CODES" \
                < "$RAW_DIR/${SPLIT}.${LANG}" \
                > "$OUT"
        fi
    done
done

# Apply BPE to monolingual
if [ ! -f "$MONO_RAW/train.bpe.de" ]; then
    subword-nmt apply-bpe -c "$BPE_CODES" \
        < "$MONO_RAW/train.de" \
        > "$MONO_RAW/train.bpe.de"
fi

# ---- Step 4: Binarize bilingual data ----
echo ""
echo "[4/5] Binarizing bilingual data with fairseq-preprocess ..."

fairseq-preprocess \
    --source-lang de \
    --target-lang en \
    --trainpref "$RAW_DIR/train.bpe" \
    --validpref "$RAW_DIR/valid.bpe" \
    --testpref  "$RAW_DIR/test.bpe" \
    --destdir "$BIN_DIR" \
    --joined-dictionary \
    --workers 8

echo "  Bilingual binary data saved to: $BIN_DIR"

# ---- Step 5: Binarize monolingual data ----
echo ""
echo "[5/5] Binarizing monolingual source data ..."

# Use the SAME dictionary as bilingual (joined dict)
fairseq-preprocess \
    --source-lang de \
    --only-source \
    --trainpref "$MONO_RAW/train.bpe" \
    --srcdict "$BIN_DIR/dict.de.txt" \
    --destdir "$MONO_BIN" \
    --workers 8

echo "  Monolingual binary data saved to: $MONO_BIN"

echo ""
echo "=========================================="
echo " Data preparation complete!"
echo " Bilingual:   $BIN_DIR"
echo " Monolingual: $MONO_BIN"
echo "=========================================="
