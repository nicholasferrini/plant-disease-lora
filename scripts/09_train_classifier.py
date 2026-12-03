"""Modulo 6, passo 2 - Il TEST PILOTA: le immagini sintetiche aiutano davvero?

IDEA IN PAROLE SEMPLICI
    Alleniamo un piccolo "riconoscitore" (sana o malata?) in tre modi diversi:
        A) solo foto VERE                          (il punto di partenza)
        B) foto vere + foto SINTETICHE             (la nostra proposta)
        C) solo foto sintetiche                    (quanto "valgono" da sole?)
    e, con --control, il GRUPPO DI CONTROLLO fatto dal pittore SENZA LoRA:
        D) foto vere + sintetiche senza LoRA       (il merito è della LoRA?)
        E) solo sintetiche senza LoRA
    e li mettiamo tutti davanti allo STESSO esame: le foto di test, vere e mai viste.
    Se B batte A, le immagini sintetiche aiutano. Se C va bene, sono molto realistiche.

    Il riconoscitore è una ResNet-18: una rete già allenata da altri a riconoscere
    1000 tipi di oggetti (ImageNet). Le cambiamo solo "l'ultima risposta" (2 classi
    invece di 1000) e la riallena un po' su di noi. Si chiama "transfer learning":
    sa già vedere bordi, colori e macchie, deve solo imparare il nostro problema.

    FORTUNA vs RISULTATO: due allenamenti identici con seed diversi danno numeri un po'
    diversi. Per non scambiare la fortuna per un miglioramento, ogni configurazione
    viene allenata 5 volte (5 seed) e riportiamo media ± deviazione standard.

    DUE ESAMI SEPARATI (vedi la scoperta sulle varietà):
        - "Loureiro 2024": sane della STESSA varietà vista in allenamento
        - "Viosinho 2025": sane di una varietà MAI vista (più vicino al campo vero)

    Le metriche:
        sensibilità = foglie MALATE riconosciute come malate (l'errore più grave è perderle)
        specificità = foglie SANE riconosciute come sane (falsi allarmi evitati)
        accuratezza bilanciata = media delle due (non premia chi dice sempre "malata")

Uso:
    python scripts/09_train_classifier.py --synthetic pilot_r16 --seeds 20
    python scripts/09_train_classifier.py --synthetic pilot_r16 --control pilot_base --seeds 20
"""

import argparse
import csv
import random
import statistics
import time

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision.models import ResNet18_Weights, resnet18

from plant_lora.config import PATHS

parser = argparse.ArgumentParser()
parser.add_argument("--synthetic", default="pilot_r16", help="cartella in data/synthetic/")
parser.add_argument("--seeds", type=int, default=5)
parser.add_argument("--epochs", type=int, default=10)
parser.add_argument("--batch", type=int, default=32)
parser.add_argument("--lr", type=float, default=3e-4)
parser.add_argument("--control", default="",
                    help="cartella di immagini fatte SENZA LoRA (es. pilot_base): aggiunge le condizioni D ed E")
parser.add_argument("--conditions", default="A,B,C,D,E")
args = parser.parse_args()

DEVICE = "cuda"
LOAD = 256          # le foto vengono caricate a 256x256...
CROP = 224          # ...e la rete ne vede un ritaglio 224x224 (la misura per cui è stata creata)
LABEL_IDS = {"healthy": 0, "downy_mildew": 1}
TEST_GROUPS = {"20240823": "Loureiro 2024", "20250618": "Viosinho 2025"}
OUT = PATHS.root / "docs" / "module6"
OUT.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 1) CARICARE LE FOTO in memoria come tensori uint8 (N, 3, 256, 256): ~1 GB, ci sta
# =============================================================================
def load_image(path) -> torch.Tensor:
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    img = ImageOps.fit(img, (LOAD, LOAD), Image.LANCZOS)          # ritaglio centrale quadrato
    t = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8)
    return t.view(LOAD, LOAD, 3).permute(2, 0, 1)


def load_set(items: list) -> tuple[torch.Tensor, torch.Tensor]:
    """items = [(percorso, etichetta)] -> (immagini, etichette)."""
    x = torch.stack([load_image(p) for p, _ in items])
    y = torch.tensor([LABEL_IDS[label] for _, label in items])
    return x, y


cache_file = PATHS.data_cache / "classifier_real_256.pt"
if cache_file.exists():
    real = torch.load(cache_file)
else:
    print("Carico le foto vere (solo la prima volta)...", flush=True)
    with open(PATHS.root / "data" / "splits" / "manifest.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["source"] == "zenodo_portugal"]
    real = {}
    for split in ["train", "val", "test"]:
        mine = [r for r in rows if r["split"] == split]
        real[split] = load_set([(PATHS.root / r["file"], r["label"]) for r in mine])
    real["test_dates"] = [r["date"] for r in rows if r["split"] == "test"]
    torch.save(real, cache_file)

syn_dir = PATHS.root / "data" / "synthetic" / args.synthetic
with open(syn_dir / "metadata.csv") as f:
    syn_items = [(syn_dir / r["file"], r["label"]) for r in csv.DictReader(f)]
print(f"Carico {len(syn_items)} immagini sintetiche...", flush=True)
synthetic = load_set(syn_items)

# Gruppo di controllo: STESSE frasi e STESSI seed, ma pittore originale senza LoRA.
# Se B (con LoRA) batte D (senza LoRA), il merito è della LoRA e non di "più immagini qualsiasi".
control = None
if args.control:
    ctl_dir = PATHS.root / "data" / "synthetic" / args.control
    with open(ctl_dir / "metadata.csv") as f:
        control = load_set([(ctl_dir / r["file"], r["label"]) for r in csv.DictReader(f)])

for name, (x, y) in [("vere train", real["train"]), ("vere val", real["val"]),
                     ("vere test", real["test"]), ("sintetiche", synthetic)]:
    print(f"  {name:11s} {len(y):4d}  (sane {(y == 0).sum().item()}, malate {(y == 1).sum().item()})")

CONDITIONS = {
    "A: solo vere": [real["train"]],
    "B: vere + sintetiche": [real["train"], synthetic],
    "C: solo sintetiche": [synthetic],
}
if control is not None:
    CONDITIONS["D: vere + sint. senza LoRA"] = [real["train"], control]
    CONDITIONS["E: solo sint. senza LoRA"] = [control]
CONDITIONS = {k: v for k, v in CONDITIONS.items() if k[0] in args.conditions.split(",")}

# Normalizzazione di ImageNet: la rete è stata allenata con colori "centrati" così
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)


def prepare(x: torch.Tensor, train: bool) -> torch.Tensor:
    """uint8 (B,3,256,256) -> float normalizzato (B,3,224,224), con "data augmentation" in train."""
    x = x.to(DEVICE).float() / 255.0
    if train:
        # Ritaglio in un punto a caso + specchio a caso: ogni epoca la rete vede varianti diverse
        i, j = random.randint(0, LOAD - CROP), random.randint(0, LOAD - CROP)
        x = x[:, :, i:i + CROP, j:j + CROP]
        if random.random() < 0.5:
            x = x.flip(3)
    else:
        m = (LOAD - CROP) // 2                      # in valutazione: sempre il ritaglio centrale
        x = x[:, :, m:m + CROP, m:m + CROP]
    return (x - MEAN) / STD


@torch.no_grad()
def predict(model, x: torch.Tensor) -> torch.Tensor:
    model.eval()
    out = [model(prepare(x[i:i + 128], train=False)).argmax(1).cpu() for i in range(0, len(x), 128)]
    return torch.cat(out)


def scores(pred: torch.Tensor, y: torch.Tensor) -> dict:
    sens = (pred[y == 1] == 1).float().mean().item()     # malate trovate
    spec = (pred[y == 0] == 0).float().mean().item()     # sane riconosciute
    return {"sensibilità": sens, "specificità": spec, "acc. bilanciata": (sens + spec) / 2}


# =============================================================================
# 2) UN ALLENAMENTO: dati -> rete allenata (scelgo l'epoca migliore sulla validazione VERA)
# =============================================================================
def train_one(datasets: list, seed: int):
    torch.manual_seed(seed)
    random.seed(seed)
    x = torch.cat([d[0] for d in datasets])
    y = torch.cat([d[1] for d in datasets])

    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)      # la rete pre-allenata
    model.fc = torch.nn.Linear(model.fc.in_features, 2)            # nuova "ultima risposta": 2 classi
    model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * ((len(y) + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)   # il lr scende piano fino a 0

    best, best_state = -1.0, None
    for epoch in range(args.epochs):
        model.train()
        order = torch.randperm(len(y))                 # ogni epoca un ordine diverso
        for k in range(0, len(y), args.batch):
            idx = order[k:k + args.batch]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(prepare(x[idx], train=True)), y[idx].to(DEVICE))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        # Validazione: foto VERE mai usate per allenare. Tengo l'epoca migliore
        # ("early stopping"): se dopo la rete peggiora, butto via il peggioramento.
        val = scores(predict(model, real["val"][0]), real["val"][1])["acc. bilanciata"]
        if val > best:
            best = val
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, best


# =============================================================================
# 3) L'ESPERIMENTO: ogni condizione x 5 seed, valutata sui due esami
# =============================================================================
test_x, test_y = real["test"]
test_dates = real["test_dates"]
results = []                                        # una riga per (condizione, seed, esame)
for cond, datasets in CONDITIONS.items():
    for seed in range(args.seeds):
        t0 = time.time()
        model, val = train_one(datasets, seed)
        pred = predict(model, test_x)
        for date, group in [*TEST_GROUPS.items(), ("all", "Totale")]:
            mask = torch.tensor([date == "all" or d == date for d in test_dates])
            results.append({"condizione": cond, "seed": seed, "esame": group,
                            **scores(pred[mask], test_y[mask])})
        tot = results[-1]
        print(f"{cond:22s} seed {seed} | val {val:.3f} | test: sens {tot['sensibilità']:.3f} "
              f"spec {tot['specificità']:.3f} bil {tot['acc. bilanciata']:.3f} ({time.time() - t0:.0f} s)",
              flush=True)

# =============================================================================
# 4) RIEPILOGO: media ± deviazione standard sui seed
# =============================================================================
METRICS = ["sensibilità", "specificità", "acc. bilanciata"]
with open(OUT / f"risultati_{args.synthetic}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["condizione", "seed", "esame", *METRICS])
    w.writeheader()
    w.writerows(results)

lines = [f"| Esame | Condizione | {' | '.join(METRICS)} |", "|---|---|" + "---|" * len(METRICS)]
for group in [*TEST_GROUPS.values(), "Totale"]:
    for cond in CONDITIONS:
        rs = [r for r in results if r["condizione"] == cond and r["esame"] == group]
        cells = []
        for m in METRICS:
            vals = [100 * r[m] for r in rs]
            sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
            cells.append(f"{statistics.mean(vals):.1f} ± {sd:.1f}")
        lines.append(f"| {group} | {cond} | {' | '.join(cells)} |")
table = "\n".join(lines)
(OUT / f"risultati_{args.synthetic}.md").write_text(table + "\n")
print("\nRisultati sul TEST (percentuali, media ± dev. std su", args.seeds, "seed):\n")
print(table)

# =============================================================================
# 5) B BATTE A DAVVERO, O È FORTUNA? (test di permutazione "a coppie")
#    Per ogni seed confronto B e A: differenza = voto B - voto A.
#    Se le sintetiche NON servissero, ogni differenza avrebbe la stessa probabilità di
#    essere positiva o negativa. Allora provo 100.000 volte a cambiare A CASO il segno
#    delle differenze e conto quante volte esce una media grande quanto la nostra (o più).
#    Quella frazione è il "p-value": la probabilità di vedere questo vantaggio per pura
#    fortuna. Sotto 0,05 (5%) si considera di solito un risultato solido.
# =============================================================================
PAIRS = [("B: vere + sintetiche", "A: solo vere"),                  # le sintetiche aiutano?
         ("B: vere + sintetiche", "D: vere + sint. senza LoRA"),    # il merito è della LoRA?
         ("D: vere + sint. senza LoRA", "A: solo vere")]            # senza LoRA aiutano lo stesso?
PAIRS = [(x, y) for x, y in PAIRS if x in CONDITIONS and y in CONDITIONS]
if PAIRS and args.seeds > 1:
    g = torch.Generator().manual_seed(0)
    stat_lines = ["", "| Confronto | Esame | differenza (punti) | vince la prima | p-value |", "|---|---|---|---|---|"]

    def by_seed(cond, group):
        rs = sorted((r for r in results if r["condizione"] == cond and r["esame"] == group),
                    key=lambda r: r["seed"])
        return torch.tensor([100 * r["acc. bilanciata"] for r in rs])

    for first, second in PAIRS:
        for group in [*TEST_GROUPS.values(), "Totale"]:
            diff = by_seed(first, group) - by_seed(second, group)
            # segni a caso: matrice (100000, n_seed) di +1 e -1
            signs = torch.randint(0, 2, (100_000, len(diff)), generator=g) * 2 - 1
            fake = (signs * diff).mean(1)
            p = ((fake.abs() >= diff.mean().abs()).float().mean()).item()   # "a due code"
            p_txt = "< 0.0001" if p < 1e-4 else f"{p:.4f}"
            stat_lines.append(f"| {first[0]} vs {second[0]} | {group} | {diff.mean():+.1f} | "
                              f"{(diff > 0).sum().item()} su {len(diff)} | {p_txt} |")
    stats = "\n".join(stat_lines)
    with open(OUT / f"risultati_{args.synthetic}.md", "a") as f:
        f.write(stats + "\n")
    print("\nConfronti seed per seed (accuratezza bilanciata):")
    print(stats)
