#!/usr/bin/env bash
# Pipeline automatica: LoRA con frase NEUTRA per la malattia, poi generazione e test.
#
#   1. embedding delle frasi neutre                         (~3 min)
#   2. allenamento LoRA neutral_r16, 3000 passi              (~80 min)
#   3. 350 malate generate con la nuova LoRA                 (~95 min)
#   4. griglia di confronto vecchia LoRA / nuova / vere      (pochi secondi)
#   5. test scenario consorzio (10/25/50 malate vere)        (~45 min)
#   6. 350 sane generate con la nuova LoRA                   (~95 min)
#   7. test scenario consorzio con sane+malate sintetiche    (~60 min)
#
# Ogni passo già completato viene saltato (si può rilanciare dopo un'interruzione).
# Avanzamento:  tail -f outputs/logs/pipeline_neutral.log
# Uso:          setsid nohup bash scripts/run_neutral_pipeline.sh >> outputs/logs/pipeline_neutral.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate

RUN=neutral_r16
CKPT=outputs/runs/$RUN/checkpoints/step_03000
EMB=text_embeddings_neutral
LOGS=outputs/logs

step() { echo; echo "=== $(date '+%H:%M') | $*"; }

step "1/7 embedding frasi neutre"
if [ ! -f data/cache/$EMB.safetensors ]; then
    python -u scripts/10_neutral_embeddings.py
else echo "già fatto"; fi

step "2/7 allenamento LoRA $RUN"
if [ ! -d "$CKPT" ]; then
    python -u scripts/06_train_lora.py --run_name $RUN --embeddings $EMB > $LOGS/train_$RUN.log 2>&1
    tail -3 $LOGS/train_$RUN.log
else echo "già fatto"; fi

step "3/7 genero 350 malate"
python -u scripts/08_generate_synthetic.py --name $RUN --checkpoint $CKPT --embeddings $EMB \
    --per_class 350 --labels downy_mildew > $LOGS/generate_${RUN}_malate.log 2>&1
tail -1 $LOGS/generate_${RUN}_malate.log

step "4/7 griglia di confronto"
python scripts/make_comparison_grid.py --dirs pilot_r16 $RUN --out docs/module6/confronto_neutra.jpg

step "5/7 test consorzio (solo malate sintetiche)"
for n in 10 25 50; do
    f=docs/module6/risultati_${RUN}_malate$n.md
    [ -f "$f" ] && { echo "n=$n già fatto"; continue; }
    python -u scripts/09_train_classifier.py --synthetic $RUN --control pilot_base --seeds 20 \
        --n_sick $n --conditions A,B,D > $LOGS/classifier_${RUN}_malate$n.log 2>&1
    grep -E "^\| Totale" "$f"
done

step "6/7 genero 350 sane"
python -u scripts/08_generate_synthetic.py --name $RUN --checkpoint $CKPT --embeddings $EMB \
    --per_class 350 --labels healthy > $LOGS/generate_${RUN}_sane.log 2>&1
tail -1 $LOGS/generate_${RUN}_sane.log

step "7/7 test consorzio (sane + malate sintetiche)"
for n in 10 25 50; do
    f=docs/module6/risultati_${RUN}_malate${n}_sintsane.md
    [ -f "$f" ] && { echo "n=$n già fatto"; continue; }
    python -u scripts/09_train_classifier.py --synthetic $RUN --control pilot_base --seeds 20 \
        --n_sick $n --syn_both --conditions A,B,D > $LOGS/classifier_${RUN}_malate${n}_sintsane.log 2>&1
    grep -E "^\| Totale" "$f"
done

step "PIPELINE FINITA"
