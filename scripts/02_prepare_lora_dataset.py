"""Modulo 1, passo 2 - Preparare le foto e le didascalie per la LoRA.

IDEA IN PAROLE SEMPLICI
    Per ogni foto dei gruppi "train" e "val" (sane E malate) creiamo:
      - una copia raddrizzata e ridimensionata a 768x768 pixel  -> .png
      - un file di testo con la sua didascalia (caption)        -> .txt (stesso nome)

    Perché anche le foto SANE?
    Nel pilota il riconoscitore riceverà immagini sintetiche di entrambe le classi.
    Se generassimo solo foglie malate, potrebbe imparare la scorciatoia
    "aspetto da immagine generata = malata". Allenando la LoRA su sane e malate
    degli stessi giorni, le due classi sintetiche avranno lo stesso "stile":
    l'unica differenza sarà la malattia.

    Le didascalie hanno due parti:
      - "zldvine"  : parola inventata (TRIGGER) presente in TUTTE le foto. Il modello
                     ci associa lo stile comune: vigneto portoghese, foto da telefono, 20-40 cm.
      - il resto   : descrive la differenza tra le classi con parole normali
                     ("downy mildew" oppure "healthy"), che il modello conosce già in parte.

Uso:
    python scripts/02_prepare_lora_dataset.py
"""

import csv
import shutil

import numpy as np
import torch
from PIL import Image, ImageOps

from plant_lora.config import MODEL, PATHS

TRIGGER = "zldvine"
CAPTIONS = {
    "downy_mildew": f"{TRIGGER} photo, close-up of a grapevine leaf on the vine with downy mildew symptoms, "
                    "yellow oily spots and brown necrotic lesions, vineyard, natural daylight",
    "healthy": f"{TRIGGER} photo, close-up of a healthy grapevine leaf on the vine, "
               "uniform green color, vineyard, natural daylight",
}

OUT_DIR = PATHS.data_processed / "lora_train"
SIZE = MODEL.resolution   # 768, dal file di configurazione


def prepare_image(path, size: int) -> Image.Image:
    """Apre una foto e la porta a un quadrato size x size, pronta per il modello."""
    img = Image.open(path)
    # Il telefono salva "come era girato" in un dato nascosto (EXIF).
    # exif_transpose ruota davvero i pixel in base a quel dato.
    img = ImageOps.exif_transpose(img)
    img = img.convert("RGB")             # 3 canali (rosso, verde, blu): niente trasparenza o scala di grigi
    # ImageOps.fit: ritaglia al centro la parte quadrata più grande e la ridimensiona.
    # LANCZOS è un metodo di ridimensionamento di alta qualità (mantiene i dettagli fini).
    return ImageOps.fit(img, (size, size), method=Image.LANCZOS)


# 1) Leggo il manifest. DictReader trasforma ogni riga del CSV in un dizionario
#    {"file": ..., "label": ..., ...}
with open(PATHS.root / "data" / "splits" / "manifest.csv", newline="") as f:
    manifest = list(csv.DictReader(f))

# 2) Per i gruppi "train" (allenamento) e "val" (controllo overfitting):
#    immagine preparata + file .txt con la didascalia, ognuno nella sua cartella.
for split, out_dir in {"train": OUT_DIR, "val": PATHS.data_processed / "lora_val"}.items():
    rows = [r for r in manifest if r["split"] == split]
    # Svuoto la cartella: se una foto è passata da train a val non deve restare in entrambe
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    # enumerate(...) dà sia il contatore i sia l'elemento r.
    for i, r in enumerate(rows):
        src = PATHS.root / r["file"]
        name = f"{r['label']}_{src.stem}"          # .stem = nome del file senza estensione
        prepare_image(src, SIZE).save(out_dir / f"{name}.png")   # PNG: nessuna perdita di qualità in più
        (out_dir / f"{name}.txt").write_text(CAPTIONS[r["label"]])
        if i % 100 == 0:
            print(f"  {split}: {i}/{len(rows)} ...")
    print(f"Preparate {len(rows)} coppie immagine+didascalia in {out_dir.relative_to(PATHS.root)}")

# 3) ISPEZIONE: come "vede" il modello una di queste immagini?
#    Per una rete neurale un'immagine è solo un TENSORE: una griglia di numeri.
example = sorted(OUT_DIR.glob("*.png"))[0]
img = Image.open(example)

arr = np.array(img)                 # PIL -> array numpy: forma (altezza, larghezza, canali)
print(f"\nEsempio: {example.name}")
print(f"numpy : shape={arr.shape}, dtype={arr.dtype}, valori {arr.min()}..{arr.max()}")

# torch.from_numpy condivide la memoria con l'array (nessuna copia).
# .permute(2, 0, 1): riordina gli assi da (H, W, C) a (C, H, W),
# l'ordine che PyTorch usa per le immagini (prima i canali).
t = torch.from_numpy(arr).permute(2, 0, 1)
# Da interi 0..255 a decimali -1..1: è l'intervallo che il VAE si aspetta.
# 0 -> -1 (nero), 255 -> +1 (massima intensità).
t = t.float() / 127.5 - 1.0
# .unsqueeze(0) aggiunge un asse in testa: il "batch" (quante immagini insieme).
# Il modello lavora sempre a gruppi, anche se il gruppo contiene una sola immagine.
t = t.unsqueeze(0)
print(f"tensore: shape={tuple(t.shape)}  -> (batch, canali, altezza, larghezza)")
print(f"         dtype={t.dtype}, valori {t.min():.2f}..{t.max():.2f}")
print(f"         memoria: {t.numel() * t.element_size() / 2**20:.1f} MiB "
      f"({t.numel():,} numeri x {t.element_size()} byte)")
print(f"didascalia: {example.with_suffix('.txt').read_text()}")
