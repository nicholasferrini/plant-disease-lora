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
- [x] Modulo 2 — Anatomia del modello e spazio latente (precalcolo di latenti ed embedding)
- [x] Modulo 3 — Configurazione LoRA
- [x] Modulo 4 — Training loop (3000 passi, ~77 min sulla RX 9070 XT, nessun overfitting)
- [x] Modulo 5 — Generazione e confronto prima/dopo a parità di seed, controllo anti-copia
- [x] Modulo 6 — **Test pilota**: classificatore sano/malato addestrato con solo foto reali
      vs reali + sintetiche, valutato su foto reali mai viste

### Fase B — Miglioramenti (solo se il pilota è promettente)

- [ ] Modulo 7 — Inpainting su foto reali + etichette automatiche (COCO/YOLO) e metadati
- [ ] Modulo 8 — Condizioni ambientali plausibili (pioggia, controluce, bagnato), concordate con agronomi
- [ ] Modulo 9 — Punto di vista di droni e rover, test di rilevamento con YOLO
- [ ] Modulo 10 — Packaging, documentazione e risultati

## Risultati del pilota

**Modulo 4: allenamento LoRA** (rank 16, 3000 passi, batch 1, lr 1e-4, 768 px). Stesse frasi e
stesso rumore di partenza; da sinistra: 2 foglie con peronospora, 2 sane.

| Modello originale (passo 0) | Con LoRA (passo 3000) |
|---|---|
| ![passo 0](docs/module4/campioni_passo_00000.jpg) | ![passo 3000](docs/module4/campioni_passo_03000.jpg) |

Errore di denoising su un insieme fisso di foto: train 0.776 → 0.759, validazione 0.788 → 0.772.
Le due curve scendono insieme con distanza costante: nessun segno di overfitting.

**Modulo 5: prima/dopo e controllo anti-copia** (`scripts/07_compare_lora.py`, checkpoint `step_03000`).
Riga sopra: modello originale; riga sotto: con LoRA. Stessa frase e stesso seed per colonna.

![prima/dopo peronospora](docs/module5/prima_dopo_peronospora.jpg)
![prima/dopo sane](docs/module5/prima_dopo_sane.jpg)

Controllo anti-copia: per ogni immagine generata cerco la foto di train più simile (similarità coseno
nello spazio latente del VAE). Le immagini generate (0.17–0.28) sono vicine al train quanto foto vere
mai viste (validazione: 0.14–0.27): nessuna copia. Le due appena sopra la soglia sono state controllate
a occhio ([figura](docs/module5/controllo_copie.jpg)). Questo controllo ha anche scoperto **9 foto
duplicate** nel dataset originale (stessi byte, nomi diversi), una delle quali divisa fra validazione
e test: ora `scripts/01_split_dataset.py` le scarta (gruppo `duplicate`).

Limite osservato: le foglie sane generate sono più tondeggianti e meno lobate di quelle vere.

**Modulo 6: test pilota.** 700 immagini sintetiche (350 peronospora, 350 sane; `scripts/08_generate_synthetic.py`,
checkpoint `step_03000`), riconoscitore ResNet-18 pre-allenato su ImageNet (`scripts/09_train_classifier.py`),
20 ripetizioni per condizione. Valutazione sulle 545 foto vere di test, separate per varietà delle foglie sane.
Accuratezza bilanciata (%), media ± dev. std:

| Esame | A: solo vere | B: vere + sintetiche | C: solo sintetiche |
|---|---|---|---|
| Loureiro 2024 (varietà vista in train) | 91.0 ± 4.0 | **95.0 ± 2.4** | 74.8 ± 6.2 |
| Viosinho 2025 (varietà mai vista) | 68.8 ± 6.8 | **78.1 ± 6.7** | 68.5 ± 5.6 |
| Totale | 76.5 ± 5.1 | **84.3 ± 5.4** | 72.5 ± 3.9 |

B batte A in 19 ripetizioni su 20 (+7.8 punti sul totale, test di permutazione a coppie p < 0.001).
Il guadagno viene soprattutto dalla specificità (meno foglie sane scambiate per malate: 61.6% → 78.0%),
in particolare sulla varietà mai vista. Tabelle complete in [docs/module6](docs/module6/).

Limiti: una sola LoRA e un solo set sintetico (la variabilità misurata è quella dell'allenamento del
riconoscitore); nel train le foglie sane sono tutte Loureiro e la varietà delle malate non è nota;
etichette del dataset non verificate da agronomi.

## Dataset

| Dataset | Uso | Licenza |
|---|---|---|
| Grapevine Leaves RGB Images of Disease Symptoms — Portogallo, 2024–2025 ([Zenodo 17343474](https://zenodo.org/records/17343474), [articolo](https://doi.org/10.1016/j.dib.2026.112743)) | Train/test del pilota, training LoRA | CC-BY 4.0 |
| A dataset for early detection and classification of Plasmopara disease — Spagna/Norvegia ([Zenodo 17368692](https://zenodo.org/records/17368692)) | Solo esplorativo: sane e malate provengono da paesi diversi | CC-BY 4.0 |

La divisione train/test è fatta **per data di scatto** (vedi `data/splits/manifest.csv` e
`scripts/01_split_dataset.py`) per evitare foto quasi identiche tra addestramento e test.
