"""Modulo 6, passo 1 - Generare il dataset SINTETICO con la LoRA.

IDEA IN PAROLE SEMPLICI
    Usiamo il pittore con i post-it (checkpoint scelto nel Modulo 5) per disegnare
    tante foglie nuove: metà con la peronospora, metà sane. Ogni immagine nasce da un
    "seed" diverso (lo scarabocchio di partenza), quindi sono tutte diverse.

    Le etichette sono GRATIS: se chiedo "foglia con peronospora", l'immagine è
    etichettata "peronospora" per costruzione. È il vantaggio dei dati sintetici.
    (Il rischio: se il pittore sbaglia, l'etichetta è sbagliata. Lo controlla il passo 2.)

    Lo script si può interrompere e rilanciare: salta le immagini già fatte.

RISULTATO
    data/synthetic/<nome>/downy_mildew_s10000.png, healthy_s10000.png, ...
    data/synthetic/<nome>/metadata.csv  -> file, classe, seed, checkpoint, guidance, passi
                                          (serve per rifare esattamente ogni immagine)

Uso:
    python scripts/08_generate_synthetic.py --per_class 350
    python scripts/08_generate_synthetic.py --per_class 350 --checkpoint none --name pilot_base   (senza LoRA)
"""

import argparse
import csv
import time

import torch
from diffusers import AutoencoderKLFlux2, Flux2KleinPipeline, Flux2Transformer2DModel, FlowMatchEulerDiscreteScheduler
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

from plant_lora.config import MODEL, PATHS

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", default="outputs/runs/pilot_r16/checkpoints/step_03000",
                    help='"none" = pittore ORIGINALE senza LoRA (gruppo di controllo D)')
parser.add_argument("--name", default="pilot_r16")
parser.add_argument("--per_class", type=int, default=350, help="immagini per classe")
# Con 4 immagini insieme la memoria della scheda non basta e tutto diventa lentissimo
# (misurato: >7 minuti per 4 immagini invece di ~1). Quindi una alla volta.
parser.add_argument("--batch", type=int, default=1, help="immagini generate insieme sulla GPU")
parser.add_argument("--steps", type=int, default=28)
parser.add_argument("--guidance", type=float, default=4.0)
parser.add_argument("--first_seed", type=int, default=10_000, help="lontano dai seed usati nei moduli 4-5")
parser.add_argument("--labels", default="downy_mildew,healthy", help="quali classi generare")
parser.add_argument("--embeddings", default="text_embeddings",
                    help="file delle frasi in data/cache/ (deve essere lo stesso usato per allenare la LoRA)")
args = parser.parse_args()

DEVICE = "cuda"
DTYPE = getattr(torch, MODEL.dtype)
OUT = PATHS.root / "data" / "synthetic" / args.name
OUT.mkdir(parents=True, exist_ok=True)

# --- La "lista della spesa": tutte le immagini da fare, (classe, seed, file) ----------
LABELS = args.labels.split(",")
SEEDS = range(args.first_seed, args.first_seed + args.per_class)
plan = [(label, s, OUT / f"{label}_s{s}.png") for label in LABELS for s in SEEDS]
todo = [p for p in plan if not p[2].exists()]       # salto quelle già generate (ripresa)
print(f"Da generare: {len(todo)} su {len(plan)} (le altre ci sono già)", flush=True)

if todo:
    E = load_file(PATHS.data_cache / f"{args.embeddings}.safetensors")
    emb = {k: E[k].to(DEVICE) for k in LABELS}
    empty = E["empty"].to(DEVICE)

    model_dir = snapshot_download(MODEL.model_id, ignore_patterns=["flux-2-klein-base-4b.safetensors"])
    transformer = Flux2Transformer2DModel.from_pretrained(model_dir, subfolder="transformer", torch_dtype=DTYPE).to(DEVICE)
    vae = AutoencoderKLFlux2.from_pretrained(model_dir, subfolder="vae", torch_dtype=DTYPE).to(DEVICE)
    pipe = Flux2KleinPipeline(scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(model_dir, subfolder="scheduler"),
                              vae=vae, text_encoder=None, tokenizer=None, transformer=transformer)
    if args.checkpoint.lower() != "none":           # "none": niente post-it, pittore originale
        pipe.load_lora_weights(str(PATHS.root / args.checkpoint))
    pipe.set_progress_bar_config(disable=True)

    start = time.time()
    done = 0
    for label in LABELS:
        mine = [p for p in todo if p[0] == label]
        for i in range(0, len(mine), args.batch):
            chunk = mine[i:i + args.batch]
            # Un generatore per OGNI immagine, col suo seed: così l'immagine "healthy_s10007"
            # si può rifare identica anche da sola, indipendentemente dal gruppo in cui è nata.
            gens = [torch.Generator(DEVICE).manual_seed(s) for _, s, _ in chunk]
            with torch.no_grad():
                images = pipe(prompt_embeds=emb[label], negative_prompt_embeds=empty,
                              num_images_per_prompt=len(chunk),     # stessa frase, len(chunk) immagini
                              height=MODEL.resolution, width=MODEL.resolution,
                              num_inference_steps=args.steps, guidance_scale=args.guidance,
                              generator=gens).images
            for img, (_, _, path) in zip(images, chunk):
                img.save(path)
            done += len(chunk)
            per_img = (time.time() - start) / done
            print(f"  {done}/{len(todo)} | {per_img:.1f} s/immagine | "
                  f"mancano ~{per_img * (len(todo) - done) / 60:.0f} min", flush=True)

# --- Metadati: una riga per immagine, per poterla rifare identica --------------------
# Elenco TUTTE le immagini presenti nella cartella (anche classi generate in un'altra
# esecuzione con --labels), così il metadata.csv non perde la classe fatta prima.
all_files = sorted(OUT.glob("*_s*.png"))
with open(OUT / "metadata.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["file", "label", "seed", "checkpoint", "guidance", "steps"])
    for path in all_files:
        label, s = path.stem.rsplit("_s", 1)
        w.writerow([path.name, label, s, args.checkpoint, args.guidance, args.steps])
print(f"Fatto: {len(plan)} immagini richieste, {len(all_files)} in tutto in {OUT.relative_to(PATHS.root)}/")
