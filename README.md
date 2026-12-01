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

Prima coltura: **vite**. Prima malattia: **peronospora** (*Plasmopara viticola*).

### Fase A — Pilota: un giro completo veloce, per verificare che il sintetico serva davvero

- [x] Modulo 0 — Scelta del modello base e struttura del repository
- [x] Modulo 1 — Dataset di peronospora: raccolta, selezione, didascalie, preprocessing
- [ ] Modulo 2 — Anatomia del modello e spazio latente (precalcolo di latenti ed embedding)
- [ ] Modulo 3 — Configurazione LoRA
- [ ] Modulo 4 — Training loop
- [ ] Modulo 5 — Generazione e confronto prima/dopo a parità di seed
- [ ] Modulo 6 — **Test pilota**: classificatore sano/malato addestrato con solo foto reali
      vs reali + sintetiche, valutato su foto reali mai viste

### Fase B — Miglioramenti (solo se il pilota è promettente)

- [ ] Modulo 7 — Inpainting su foto reali + etichette automatiche (COCO/YOLO) e metadati
- [ ] Modulo 8 — Condizioni ambientali plausibili (pioggia, controluce, bagnato), concordate con agronomi
- [ ] Modulo 9 — Punto di vista di droni e rover, test di rilevamento con YOLO
- [ ] Modulo 10 — Packaging, documentazione e risultati

## Dataset

| Dataset | Uso | Licenza |
|---|---|---|
| Grapevine Leaves RGB Images of Disease Symptoms — Portogallo, 2024–2025 ([Zenodo 17343474](https://zenodo.org/records/17343474), [articolo](https://doi.org/10.1016/j.dib.2026.112743)) | Train/test del pilota, training LoRA | CC-BY 4.0 |
| A dataset for early detection and classification of Plasmopara disease — Spagna/Norvegia ([Zenodo 17368692](https://zenodo.org/records/17368692)) | Solo esplorativo: sane e malate provengono da paesi diversi | CC-BY 4.0 |

La divisione train/test è fatta **per data di scatto** (vedi `data/splits/manifest.csv` e
`scripts/01_split_dataset.py`) per evitare foto quasi identiche tra addestramento e test.
