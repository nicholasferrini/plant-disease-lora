# plant-disease-lora

Fine-tuning **LoRA** di **FLUX.2 [klein] base 4B** per generare immagini fotorealistiche di foglie
affette da patologie specifiche, come dataset sintetico per il monitoraggio con droni
in agricoltura preventiva.

> 🚧 Work in progress: il progetto è sviluppato per moduli (vedi Roadmap).

## Hardware e ambiente

| Componente | Valore |
|---|---|
| GPU | AMD Radeon RX 9070 XT, 16 GB (RDNA 4, gfx1201) |
| Stack | WSL2 Ubuntu 24.04, ROCm 7.2.1, PyTorch (build ROCm), Python 3.12 |
| Librerie | diffusers, transformers, peft, accelerate, datasets |

## Struttura

```
data/raw/          immagini originali (non versionate)
data/processed/    immagini preprocessate + caption .txt
data/cache/        latenti VAE ed embedding di testo precalcolati
src/plant_lora/    codice riutilizzabile (config, dataset, training)
scripts/           script eseguibili, numerati per modulo
notebooks/         esplorazione e visualizzazioni
outputs/           checkpoint LoRA e immagini generate
docs/              note tecniche e figure per il README
```

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
# 1) PyTorch dall'indice ROCm (NON da PyPI)
# 2) il pacchetto del progetto in modalità "editable"
pip install -e .
python scripts/00_check_env.py
```

## Roadmap

- [x] Modulo 0 — Scelta del modello base e struttura del repository
- [ ] Modulo 1 — Dataset, captioning, preprocessing
- [ ] Modulo 2 — Anatomia del modello e spazio latente
- [ ] Modulo 3 — Configurazione LoRA
- [ ] Modulo 4 — Training loop
- [ ] Modulo 5 — Inferenza, confronto before/after, packaging
