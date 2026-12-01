"""Modulo 1, passo 1 - Dividere le foto in gruppi (train / val / test / extra).

IDEA IN PAROLE SEMPLICI
    Le foto di TEST sono l'"esame finale" del Modulo 6: il riconoscitore non
    deve MAI vederle prima, e nemmeno la LoRA (altrimenti le immagini sintetiche
    potrebbero "copiare" le foto d'esame e falsare il risultato).

    Dividiamo PER DATA e non a caso: foto scattate a pochi secondi di distanza
    ritraggono spesso la stessa foglia. Se una finisse in train e la sua "gemella"
    in test, l'esame sarebbe truccato senza volerlo.

    Usiamo per train/test solo le date in cui sono state fotografate SIA foglie
    sane SIA malate: se in una data ci fossero solo foglie sane, il riconoscitore
    potrebbe imparare "luce di settembre = sana" (la scorciatoia vista col dataset
    spagnolo).

    Le foto malate di giorni SENZA foto sane (e quelle spagnole) vanno nel gruppo
    "extra": non le usiamo nel pilota, perché anche la LoRA deve vedere sane e
    malate negli STESSI giorni (altrimenti le immagini sintetiche malate avrebbero
    un "look" diverso da quelle sane: un'altra scorciatoia).

RISULTATO
    data/splits/manifest.csv : una riga per foto -> file, sorgente, classe, data, gruppo
    (gruppi: train, val, test, extra, unused, duplicate = copia identica di un'altra foto)
    È un file piccolo e va su GitHub: documenta esattamente l'esperimento.

Uso:
    python scripts/01_split_dataset.py
"""

import csv
import hashlib
import re
from collections import Counter

from plant_lora.config import PATHS

# Le due date d'esame: una per anno (2024 e 2025), entrambe con sane e malate.
TEST_DATES = {"20240823", "20250618"}

# Espressione regolare (regex): cerca "IMG_" seguito da 8 cifre.
# Le parentesi ( ) "catturano" le 8 cifre, cioè la data AAAAMMGG.
DATE_PATTERN = re.compile(r"IMG_(\d{8})_")

# Per ogni dataset: cartella -> nome della classe che usiamo noi.
SOURCES = {
    "zenodo_portugal": {"downy_mildew": "downy_mildew", "healthy": "healthy"},
    "zenodo_plasmopara": {"disease": "downy_mildew", "healthy": "healthy"},
}


def date_from_name(filename: str) -> str | None:
    """Estrae la data dal nome del file. `str | None` = restituisce una stringa oppure None."""
    match = DATE_PATTERN.search(filename)
    return match.group(1) if match else None   # group(1) = il primo gruppo catturato


# 1) Raccolgo tutte le foto in una lista di dizionari (una "riga" per foto).
rows = []
for source, folders in SOURCES.items():          # .items() dà le coppie (chiave, valore)
    for folder, label in folders.items():
        folder_path = PATHS.data_raw / source / folder
        # sorted(...) = ordine alfabetico: così il risultato è sempre identico (riproducibile)
        for img in sorted(folder_path.glob("*.jp*g")):   # *.jpg e *.jpeg
            rows.append({
                # relative_to: salvo il percorso relativo alla radice del progetto,
                # così il CSV funziona anche su un altro PC
                "file": str(img.relative_to(PATHS.root)),
                "source": source,
                "label": label,
                "date": date_from_name(img.name) or "",   # `or ""`: se None metto stringa vuota
            })

# 2) Trovo le date "condivise" del dataset portoghese (sane E malate lo stesso giorno).
#    Questa è una "set comprehension": costruisce un insieme in una riga.
pt = [r for r in rows if r["source"] == "zenodo_portugal"]
dates_healthy = {r["date"] for r in pt if r["label"] == "healthy"}
dates_disease = {r["date"] for r in pt if r["label"] == "downy_mildew"}
shared_dates = dates_healthy & dates_disease     # "&" tra insiemi = intersezione

# 3) Assegno a ogni foto il suo gruppo.
for r in rows:
    if r["source"] != "zenodo_portugal":
        # Dataset spagnolo: sane e malate vengono da paesi diversi -> mai nel test pilota.
        r["split"] = "extra" if r["label"] == "downy_mildew" else "unused"
    elif r["date"] in TEST_DATES:
        r["split"] = "test"
    elif r["date"] in shared_dates:
        r["split"] = "train"
    else:
        # Date con una sola classe: malate -> "extra" (per esperimenti futuri); sane -> scartate.
        r["split"] = "extra" if r["label"] == "downy_mildew" else "unused"

# 3a) DOPPIONI: nel dataset originale alcune foto sono copie IDENTICHE salvate con un altro
#     nome (a volte anche con un'altra data nel nome!). Il controllo anti-copia del Modulo 5
#     ne ha trovata una divisa fra val e test: l'esame sarebbe stato truccato.
#     Riconosco i doppioni dall'"impronta digitale" del file (hash MD5: stessi byte = stessa
#     impronta) e ne tengo UNA sola copia. Priorità: test > train > il resto, così l'esame
#     resta intatto e le copie spariscono dagli altri gruppi.
PRIORITY = {"test": 0, "train": 1, "extra": 2, "unused": 3}
copies = {}
for r in rows:
    digest = hashlib.md5((PATHS.root / r["file"]).read_bytes()).hexdigest()
    copies.setdefault(digest, []).append(r)
n_dup = 0
for group in copies.values():
    group.sort(key=lambda r: (PRIORITY[r["split"]], r["file"]))   # la copia da tenere va per prima
    for r in group[1:]:
        r["split"] = "duplicate"
        n_dup += 1

# 3b) VALIDAZIONE: per ogni (data, classe) del train, le ULTIME foto in ordine di orario
#     diventano "val". Servono a controllare l'overfitting durante l'allenamento LoRA:
#     il modello non le vede mai, quindi se l'errore su di loro sale mentre quello sul
#     train scende, sta imparando a memoria. Prendo un blocco finale (non foto a caso)
#     perché foto consecutive ritraggono spesso la stessa pianta: così val e train
#     contengono piante diverse.
VAL_FRACTION = 0.10
groups = {}
for r in rows:
    if r["split"] == "train":
        # setdefault: se la chiave non c'è crea una lista vuota, poi ci aggiunge la riga
        groups.setdefault((r["date"], r["label"]), []).append(r)
for group in groups.values():
    group.sort(key=lambda r: r["file"])            # il nome contiene l'orario: ordine cronologico
    n_val = round(len(group) * VAL_FRACTION)
    for r in group[len(group) - n_val:]:           # le ultime n_val foto del gruppo
        r["split"] = "val"

# 4) Salvo il CSV. `with` apre il file e lo CHIUDE da solo alla fine del blocco,
#    anche se nel mezzo succede un errore (è un context manager, come torch.no_grad()).
out_dir = PATHS.root / "data" / "splits"
out_dir.mkdir(parents=True, exist_ok=True)      # crea la cartella se non esiste
out_file = out_dir / "manifest.csv"
with open(out_file, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["file", "source", "label", "date", "split"])
    writer.writeheader()
    writer.writerows(rows)

# 5) Riepilogo: Counter conta quante volte compare ogni coppia (gruppo, classe).
print(f"Date condivise: {sorted(shared_dates)}")
print(f"Date di test:   {sorted(TEST_DATES)}")
print(f"Doppioni scartati: {n_dup}\n")
counts = Counter((r["split"], r["label"]) for r in rows)
for (split, label), n in sorted(counts.items()):
    print(f"{split:10s} {label:13s} {n:5d}")
print(f"\nSalvato: {out_file.relative_to(PATHS.root)} ({len(rows)} righe)")
