"""Modulo 5 - Prima/dopo e controllo "anti-copia" della LoRA.

IDEA IN PAROLE SEMPLICI
    1) PRIMA / DOPO
       Chiediamo la STESSA cosa (stessa frase, stesso rumore di partenza = stesso seed)
       al pittore originale e al pittore con i post-it LoRA. L'unica differenza tra
       le due immagini è la LoRA: così si vede esattamente cosa ha imparato.

    2) CONTROLLO ANTI-COPIA
       Una LoRA può "imparare a memoria" e ridisegnare quasi identica una foto di
       allenamento. Per immagini che finiranno in un dataset sarebbe un problema:
       non aggiungerebbero niente di nuovo.

       Come lo misuriamo: comprimo ogni immagine generata con il VAE (lo stesso
       formato della cache) e cerco la foto di allenamento PIÙ SIMILE fra tutte le 715
       (e le loro versioni specchiate). La somiglianza è la "similarità coseno":
       1.0 = identiche, valori più bassi = più diverse.

       Ma "quanto simile è troppo simile"? Serve un METRO DI PARAGONE: faccio lo stesso
       calcolo con le foto VERE di validazione, che sono foto nuove (piante diverse,
       mai viste). Se le immagini generate sono vicine al train QUANTO le foto vere nuove,
       non sono copie. Se fossero molto più vicine (quasi 1.0), sarebbero copie.

RISULTATO
    docs/module5/prima_dopo_peronospora.jpg   riga sopra: originale, riga sotto: LoRA
    docs/module5/prima_dopo_sane.jpg
    docs/module5/controllo_copie.jpg          ogni immagine LoRA accanto alla foto di train più simile
    outputs/module5/                          le singole immagini generate a piena risoluzione

Uso:
    python scripts/07_compare_lora.py --checkpoint outputs/runs/pilot_r16/checkpoints/step_03000
"""

import argparse
import csv
import gc

import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLFlux2, Flux2KleinPipeline, Flux2Transformer2DModel, FlowMatchEulerDiscreteScheduler
from huggingface_hub import snapshot_download
from PIL import Image, ImageDraw
from safetensors.torch import load_file

from plant_lora.config import MODEL, PATHS

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", default="outputs/runs/pilot_r16/checkpoints/step_03000")
parser.add_argument("--per_class", type=int, default=6, help="quante immagini per classe")
parser.add_argument("--steps", type=int, default=28)
parser.add_argument("--guidance", type=float, default=4.0)
args = parser.parse_args()

DEVICE = "cuda"
DTYPE = getattr(torch, MODEL.dtype)
SEEDS = list(range(100, 100 + args.per_class))   # seed MAI usati in allenamento (là erano 0-3)
THUMB = 256                                      # lato delle miniature nelle griglie
DOCS = PATHS.root / "docs" / "module5"
OUT = PATHS.root / "outputs" / "module5"
DOCS.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

# --- 1) Pittore + compressore, senza il lettore (usiamo gli embedding già calcolati) ----
E = load_file(PATHS.data_cache / "text_embeddings.safetensors")
PROMPTS = {"peronospora": E["downy_mildew"].to(DEVICE), "sane": E["healthy"].to(DEVICE)}
empty = E["empty"].to(DEVICE)

model_dir = snapshot_download(MODEL.model_id, ignore_patterns=["flux-2-klein-base-4b.safetensors"])
transformer = Flux2Transformer2DModel.from_pretrained(model_dir, subfolder="transformer", torch_dtype=DTYPE).to(DEVICE)
vae = AutoencoderKLFlux2.from_pretrained(model_dir, subfolder="vae", torch_dtype=DTYPE).to(DEVICE)
pipe = Flux2KleinPipeline(scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(model_dir, subfolder="scheduler"),
                          vae=vae, text_encoder=None, tokenizer=None, transformer=transformer)
pipe.set_progress_bar_config(disable=True)       # niente barra per ogni immagine: stampo io


def generate(label: str, seed: int) -> Image.Image:
    with torch.no_grad():
        return pipe(prompt_embeds=PROMPTS[label], negative_prompt_embeds=empty,
                    height=MODEL.resolution, width=MODEL.resolution,
                    num_inference_steps=args.steps, guidance_scale=args.guidance,
                    generator=torch.Generator(DEVICE).manual_seed(seed)).images[0]


def generate_all(tag: str) -> dict:
    """Genera per ogni classe un'immagine per seed. Restituisce {classe: [immagini]}."""
    result = {}
    for label in PROMPTS:
        result[label] = []
        for seed in SEEDS:
            img = generate(label, seed)
            img.save(OUT / f"{tag}_{label}_seed{seed}.png")
            result[label].append(img)
            print(f"  {tag:9s} {label:12s} seed {seed}", flush=True)
    return result


# --- 2) PRIMA: pittore originale; DOPO: stessi seed con la LoRA ----------------------
print("Genero con il pittore ORIGINALE...")
before = generate_all("originale")
# load_lora_weights legge il file .safetensors dei post-it e li attacca al pittore
pipe.load_lora_weights(str(PATHS.root / args.checkpoint))
print(f"LoRA caricata da {args.checkpoint}\nGenero con la LoRA...")
after = generate_all("lora")

for label in PROMPTS:
    # Griglia: colonne = seed, riga 0 = originale, riga 1 = LoRA
    grid = Image.new("RGB", (THUMB * len(SEEDS), THUMB * 2), "white")
    for col in range(len(SEEDS)):
        grid.paste(before[label][col].resize((THUMB, THUMB)), (THUMB * col, 0))
        grid.paste(after[label][col].resize((THUMB, THUMB)), (THUMB * col, THUMB))
    grid.save(DOCS / f"prima_dopo_{label}.jpg", quality=88)
print(f"Salvate le griglie prima/dopo in {DOCS.relative_to(PATHS.root)}/")

# Libero la GPU dal pittore: per il controllo serve solo il compressore
del pipe, transformer
gc.collect()
torch.cuda.empty_cache()

# --- 3) CONTROLLO ANTI-COPIA -----------------------------------------------------------
bn_mean = vae.bn.running_mean.view(1, -1, 1, 1)
bn_std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps)


def encode(img: Image.Image) -> torch.Tensor:
    """Immagine -> latente nello STESSO formato della cache del Modulo 2 (128, 48, 48)."""
    t = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8).view(img.height, img.width, 3)
    x = (t.permute(2, 0, 1).float() / 127.5 - 1.0).unsqueeze(0).to(DEVICE, DTYPE)
    with torch.no_grad():
        z = Flux2KleinPipeline._patchify_latents(vae.encode(x).latent_dist.mode())
    return ((z - bn_mean) / bn_std)[0].float().cpu()


def unit_rows(x: torch.Tensor) -> torch.Tensor:
    """(N, 128, 48, 48) -> (N, 294912) con ogni riga di lunghezza 1.
    Così il prodotto tra due righe è proprio la similarità coseno."""
    return F.normalize(x.flatten(1).float(), dim=1)   # flatten(1): "srotola" tutto tranne l'asse N


train = load_file(PATHS.data_cache / "latents.safetensors")
n_train = len(train["latents"])
# Cerco sia fra le foto originali sia fra quelle specchiate: una copia specchiata è sempre una copia
bank = unit_rows(torch.cat([train["latents"], train["latents_flip"]]))
with open(PATHS.data_cache / "latents_index.csv") as f:
    train_files = [row["file"] for row in csv.DictReader(f)]


def nearest(queries: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per ogni riga: similarità con la foto di train più vicina, e il suo indice."""
    sims = unit_rows(queries) @ bank.T     # "@" = prodotto matriciale: (Q, D) x (D, 1430) -> (Q, 1430)
    best, idx = sims.max(dim=1)            # il massimo su ogni riga
    return best, idx % n_train             # % n_train: l'indice della versione specchiata -> foto originale


# Metro di paragone: le foto vere di validazione (piante nuove, mai viste)
val_best, _ = nearest(load_file(PATHS.data_cache / "latents_val.safetensors")["latents"])

gen_imgs = [img for label in PROMPTS for img in after[label]]
gen_names = [f"{label} seed {s}" for label in PROMPTS for s in SEEDS]
gen_best, gen_idx = nearest(torch.stack([encode(im) for im in gen_imgs]))


def describe(name: str, s: torch.Tensor) -> None:
    print(f"  {name:28s} media {s.mean():.3f} | min {s.min():.3f} | max {s.max():.3f}")


print("\nSimilarità con la foto di train più vicina (1.0 = identica):")
describe("foto VERE nuove (validazione)", val_best)
describe("immagini GENERATE con LoRA", gen_best)
for name, s, i in zip(gen_names, gen_best, gen_idx):
    print(f"    {name:22s} {s:.3f}  <- {train_files[i]}")

limit = val_best.max()
suspicious = (gen_best > limit).sum().item()
print(f"\nImmagini generate più vicine al train della foto vera più vicina ({limit:.3f}): {suspicious}"
      f" su {len(gen_best)}")
print("✅ nessun segno di copia" if suspicious == 0 else "⚠️ controllare a occhio quelle sopra la soglia")

# Figura: coppie (generata | foto di train più simile), 4 coppie per riga
PAIRS_PER_ROW = 4
rows = (len(gen_imgs) + PAIRS_PER_ROW - 1) // PAIRS_PER_ROW      # divisione arrotondata per eccesso
fig = Image.new("RGB", (PAIRS_PER_ROW * (2 * THUMB + 16), rows * (THUMB + 24)), "white")
draw = ImageDraw.Draw(fig)
for k, (img, s, i) in enumerate(zip(gen_imgs, gen_best, gen_idx)):
    x = (k % PAIRS_PER_ROW) * (2 * THUMB + 16)
    y = (k // PAIRS_PER_ROW) * (THUMB + 24)
    real = Image.open(PATHS.data_processed / "lora_train" / train_files[i]).convert("RGB")
    fig.paste(img.resize((THUMB, THUMB)), (x, y))
    fig.paste(real.resize((THUMB, THUMB)), (x + THUMB, y))
    # niente accenti nel testo: il font di base di PIL non li ha
    draw.text((x + 4, y + THUMB + 4), f"generata | train piu simile  sim {s:.3f}", fill="black")
fig.save(DOCS / "controllo_copie.jpg", quality=88)
print(f"Salvato {(DOCS / 'controllo_copie.jpg').relative_to(PATHS.root)}")
