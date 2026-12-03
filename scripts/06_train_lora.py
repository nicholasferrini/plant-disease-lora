"""Modulo 4 - Il training loop: insegnare la peronospora al pittore.

IDEA IN PAROLE SEMPLICI (il "restauratore" del Modulo 2)
    Ripetiamo migliaia di volte questo esercizio:
      1. prendo il latente di una foto VERA (dalla cache)               -> x0
      2. scelgo a caso "quanto sporcarla": t tra 0 (pulita) e 1 (solo rumore)
      3. la sporco:  xt = (1 - t)·x0 + t·rumore
      4. il pittore guarda xt (+ la didascalia) e indovina la DIREZIONE per
         tornare indietro. La risposta giusta la conosciamo:  rumore - x0
         (questa formulazione si chiama "flow matching")
      5. errore = media dei (indovinato - giusto)²   -> la LOSS
      6. backpropagation: PyTorch calcola come cambiare ogni numero dei post-it
         per ridurre l'errore (i "gradienti"), e l'ottimizzatore li cambia un pochino

    Il TRUCCO promesso (caption dropout): nel 10% dei passi diamo la frase VUOTA.
    Così il modello sa disegnare anche "senza istruzioni", e in generazione possiamo
    confrontare "con frase" e "senza frase" per spingere di più verso la frase
    (si chiama classifier-free guidance: è il parametro guidance_scale).

CONTROLLO OVERFITTING (le due curve)
    Ogni eval_every passi misuro l'errore, SENZA allenare, su due gruppi:
      - "train":       79 foto prese dal train (il modello le studia)
      - "validazione": le 79 foto val (il modello non le vede MAI)
    Sempre con lo STESSO rumore e le STESSE quantità di rumore (t = 0.4 e 0.7),
    così i numeri sono confrontabili tra un controllo e l'altro (la loss normale
    invece cambia a ogni passo per il rumore casuale).
    Se "train" scende ma "validazione" risale -> il modello impara a memoria: fermarsi prima.

COSA PRODUCE (in outputs/runs/<run_name>/)
    tensorboard/            grafici da vedere nel browser
    samples/step_XXXX.png   4 immagini di prova (2 malate, 2 sane), stesso seed ogni volta
    checkpoints/step_XXXX/  i "post-it" salvati (~36 MB ciascuno)

Uso:
    python scripts/06_train_lora.py                         # allenamento completo
    python scripts/06_train_lora.py --steps 20 --run_name prova --sample_every 10 --save_every 20
    Ctrl+C interrompe e SALVA comunque i post-it fin lì.
"""

import argparse
import math
import time
from dataclasses import dataclass, fields

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import (AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler,
                       Flux2KleinPipeline, Flux2Transformer2DModel)
from huggingface_hub import snapshot_download
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from PIL import Image
from safetensors.torch import load_file
from torch.utils.tensorboard import SummaryWriter

from plant_lora.config import LORA, MODEL, PATHS


@dataclass
class TrainConfig:
    run_name: str = "pilot_r16"
    steps: int = 3000             # quanti esercizi in totale
    lr: float = 1e-4              # learning rate: quanto è "grande" ogni correzione
    warmup_steps: int = 100       # all'inizio correzioni piccole, poi piene
    batch_size: int = 1           # foto per passo (1 = 1,1 s/passo sulla tua GPU)
    caption_dropout: float = 0.1  # 10% dei passi con frase vuota
    save_every: int = 500
    sample_every: int = 500
    eval_every: int = 500         # curve train/validazione: un punto per ogni checkpoint salvato (~1:45 min ciascuno)
    sample_steps: int = 28        # passi di "pulizia" per le immagini di prova
    guidance: float = 4.0         # quanto spingere verso la frase in generazione
    seed: int = 42
    embeddings: str = "text_embeddings"   # file in data/cache/ con le frasi (es. text_embeddings_neutral)


# --- Impostazioni modificabili da riga di comando -----------------------------
# Per ogni campo della dataclass creo un'opzione --nome. fields() elenca i campi;
# type(f.default) è int, float o str: argparse converte il testo nel tipo giusto.
parser = argparse.ArgumentParser()
for f in fields(TrainConfig):
    parser.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
cfg = TrainConfig(**vars(parser.parse_args()))     # **dict = passa le chiavi come argomenti

DEVICE = "cuda"
DTYPE = getattr(torch, MODEL.dtype)
RUN_DIR = PATHS.root / "outputs" / "runs" / cfg.run_name
(RUN_DIR / "samples").mkdir(parents=True, exist_ok=True)
torch.manual_seed(cfg.seed)          # stesso seed = stessa sequenza di numeri "casuali": riproducibile
print(cfg)

# =============================================================================
# 1) DATI: tutto dalla cache del Modulo 2 (in RAM, ~1 GB)
# =============================================================================
cache = load_file(PATHS.data_cache / "latents.safetensors")
latents, latents_flip, labels = cache["latents"], cache["latents_flip"], cache["labels"]
val = load_file(PATHS.data_cache / "latents_val.safetensors")
E = load_file(PATHS.data_cache / f"{cfg.embeddings}.safetensors")
# Una "tabella" con le 3 frasi: riga 0 = sana, 1 = malata, 2 = vuota
emb_table = torch.cat([E["healthy"], E["downy_mildew"], E["empty"]]).to(DEVICE)
N = len(latents)
print(f"Dati: {N} latenti ({(labels == 1).sum()} malate), embedding {tuple(emb_table.shape)}")

# =============================================================================
# 2) MODELLO: pittore congelato + post-it LoRA allenabili
# =============================================================================
model_dir = snapshot_download(MODEL.model_id, ignore_patterns=["flux-2-klein-base-4b.safetensors"])
transformer = Flux2Transformer2DModel.from_pretrained(model_dir, subfolder="transformer", torch_dtype=DTYPE).to(DEVICE)
transformer.requires_grad_(False)
transformer.add_adapter(LoraConfig(r=LORA.rank, lora_alpha=LORA.alpha,
                                   init_lora_weights="gaussian", target_modules=LORA.target_modules))
params = [p for p in transformer.parameters() if p.requires_grad]
for p in params:
    # I post-it in float32: le correzioni sono minuscole e in bf16 si "perderebbero" negli arrotondamenti
    p.data = p.data.float()
# Gradient checkpointing: invece di ricordare TUTTI i risultati intermedi per la backpropagation,
# ne ricorda solo alcuni e ricalcola gli altri quando servono. Meno VRAM, un po' più lento.
transformer.enable_gradient_checkpointing()
print(f"Parametri allenabili: {sum(p.numel() for p in params) / 1e6:.1f} M")

# AdamW: l'ottimizzatore. Oltre al gradiente ricorda una "media mobile" delle correzioni
# passate, così i passi sono più stabili (come una palla che rotola con inerzia).
optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=1e-4)
# Warmup: il learning rate sale da 0 al valore pieno nei primi 100 passi, poi resta costante.
# `lambda s: ...` è una funzione anonima scritta in una riga.
lr_sched = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / cfg.warmup_steps))

# Per le immagini di prova: compressore + pipeline SENZA lettore (usiamo gli embedding in cache)
vae = AutoencoderKLFlux2.from_pretrained(model_dir, subfolder="vae", torch_dtype=DTYPE).to(DEVICE)
pipe = Flux2KleinPipeline(scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(model_dir, subfolder="scheduler"),
                          vae=vae, text_encoder=None, tokenizer=None, transformer=transformer)
pipe.set_progress_bar_config(disable=True)

writer = SummaryWriter(log_dir=str(RUN_DIR / "tensorboard"))

# =============================================================================
# 3) FUNZIONI DI SUPPORTO
# =============================================================================
SAMPLE_PLAN = [(1, 0), (1, 1), (0, 2), (0, 3)]   # (riga della frase, seed): 2 malate, 2 sane


def make_samples(step: int) -> None:
    """Genera le 4 immagini di prova e le salva (file + TensorBoard)."""
    transformer.eval()
    images = []
    with torch.no_grad():
        for row, seed in SAMPLE_PLAN:
            out = pipe(prompt_embeds=emb_table[row:row + 1], negative_prompt_embeds=emb_table[2:3],
                       height=MODEL.resolution, width=MODEL.resolution,
                       num_inference_steps=cfg.sample_steps, guidance_scale=cfg.guidance,
                       generator=torch.Generator(DEVICE).manual_seed(seed))
            images.append(out.images[0].resize((384, 384)))
    transformer.train()
    grid = Image.new("RGB", (384 * 4, 384))
    for i, im in enumerate(images):
        grid.paste(im, (384 * i, 0))
    grid.save(RUN_DIR / "samples" / f"step_{step:05d}.png")       # :05d = 5 cifre con zeri davanti
    writer.add_image("prove/malata,malata,sana,sana", np.array(grid), step, dataformats="HWC")


def save_lora(tag: str) -> None:
    """Salva SOLO i post-it (non il pittore intero) in formato caricabile da diffusers."""
    state = {k: v.to(DTYPE) for k, v in get_peft_model_state_dict(transformer).items()}
    Flux2KleinPipeline.save_lora_weights(RUN_DIR / "checkpoints" / tag, transformer_lora_layers=state)
    print(f"  💾 salvato checkpoints/{tag}")


# --- Set fissi per le curve train/validazione -------------------------------
EVAL_T = (0.4, 0.7)
g = torch.Generator().manual_seed(1234)          # generatore separato: non disturba il resto
train_pick = torch.randperm(N, generator=g)[:len(val["latents"])]   # 79 foto di train a caso, sempre le stesse
EVAL_SETS = {
    "train": (latents[train_pick], labels[train_pick]),
    "validazione": (val["latents"], val["labels"]),
}
# Rumore fisso per ogni foto (salvato una volta): stesso esercizio a ogni controllo
EVAL_NOISE = {k: torch.randn(x.shape, generator=g, dtype=x.dtype) for k, (x, _) in EVAL_SETS.items()}


def evaluate(step: int) -> None:
    """Errore medio (senza allenare) sui due set fissi -> un punto per ogni curva."""
    transformer.eval()
    t0 = time.time()
    results = {}
    with torch.no_grad():
        for name, (x_all, y_all) in EVAL_SETS.items():
            total, count = 0.0, 0
            for start in range(0, len(x_all), 4):                  # a gruppi di 4
                x0 = x_all[start:start + 4].to(DEVICE)
                noise = EVAL_NOISE[name][start:start + 4].to(DEVICE)
                emb = emb_table[y_all[start:start + 4].to(DEVICE)]
                b = len(x0)
                for tv in EVAL_T:
                    t = torch.full((b,), tv, device=DEVICE)        # tensore pieno del valore tv
                    xt = (1 - tv) * x0 + tv * noise
                    with torch.autocast(DEVICE, dtype=DTYPE):
                        pred = transformer(hidden_states=Flux2KleinPipeline._pack_latents(xt),
                                           encoder_hidden_states=emb, timestep=t,
                                           img_ids=Flux2KleinPipeline._prepare_latent_ids(xt).to(DEVICE),
                                           txt_ids=Flux2KleinPipeline._prepare_text_ids(emb).to(DEVICE),
                                           return_dict=False)[0]
                    target = Flux2KleinPipeline._pack_latents(noise - x0)
                    total += F.mse_loss(pred.float(), target.float(), reduction="sum").item()
                    count += target.numel()
            results[name] = total / count
    transformer.train()
    # add_scalars: più curve nello STESSO grafico
    writer.add_scalars("overfitting", results, step)
    print(f"  📉 passo {step}: errore train {results['train']:.4f} | validazione {results['validazione']:.4f}  ({time.time() - t0:.0f} s)",
          flush=True)


# Le coordinate dei token sono uguali per tutte le foto (stessa dimensione): le calcolo una volta
img_ids = Flux2KleinPipeline._prepare_latent_ids(latents[:cfg.batch_size]).to(DEVICE)
txt_ids = Flux2KleinPipeline._prepare_text_ids(emb_table[:cfg.batch_size]).to(DEVICE)

# =============================================================================
# 4) IL TRAINING LOOP
# =============================================================================
print("\nImmagini di prova del modello ORIGINALE (passo 0)...")
make_samples(0)
evaluate(0)
transformer.train()
loss_avg, t_start = None, time.time()

try:
    for step in range(1, cfg.steps + 1):
        # --- 1. scelgo le foto (a caso) e, a caso, la versione normale o specchiata
        idx = torch.randint(0, N, (cfg.batch_size,))
        use_flip = torch.rand(cfg.batch_size) < 0.5
        # torch.where(condizione, a, b): prende a dove la condizione è vera, b altrimenti.
        # [:, None, None, None] aggiunge 3 assi finti per "allineare" la forma a (B, 128, 48, 48)
        x0 = torch.where(use_flip[:, None, None, None], latents_flip[idx], latents[idx]).to(DEVICE)

        # --- 2. la frase: quella della classe, oppure (10%) quella vuota
        rows = labels[idx].clone()
        rows[torch.rand(cfg.batch_size) < cfg.caption_dropout] = 2
        emb = emb_table[rows.to(DEVICE)]

        # --- 3. quanto rumore: t = sigmoid(numero casuale normale) -> più spesso valori
        #        intermedi (0.3-0.7), dove c'è più da imparare, raramente gli estremi
        t = torch.sigmoid(torch.randn(cfg.batch_size, device=DEVICE))
        noise = torch.randn_like(x0)
        t_ = t.view(-1, 1, 1, 1)                    # (B,) -> (B, 1, 1, 1) per moltiplicare il latente
        xt = (1 - t_) * x0 + t_ * noise             # la foto "sporcata"
        target = noise - x0                         # la risposta giusta: la direzione

        # --- 4. il pittore indovina (forward pass). autocast = calcoli in bf16 dove è sicuro
        with torch.autocast(DEVICE, dtype=DTYPE):
            pred = transformer(hidden_states=Flux2KleinPipeline._pack_latents(xt), encoder_hidden_states=emb,
                               timestep=t, img_ids=img_ids, txt_ids=txt_ids, return_dict=False)[0]

        # --- 5. l'errore (MSE = media dei quadrati delle differenze), in float32 per precisione
        loss = F.mse_loss(pred.float(), Flux2KleinPipeline._pack_latents(target).float())

        # --- 6. backpropagation + correzione dei post-it
        loss.backward()                              # calcola i gradienti (solo per i post-it)
        torch.nn.utils.clip_grad_norm_(params, 1.0)  # "cintura di sicurezza": limita correzioni enormi
        optimizer.step()                             # applica le correzioni
        lr_sched.step()
        optimizer.zero_grad(set_to_none=True)        # azzera i gradienti per il prossimo passo

        # --- registro e stampo i progressi
        l = loss.item()
        if math.isnan(l):
            raise RuntimeError("La loss è NaN: l'allenamento è diventato instabile")
        loss_avg = l if loss_avg is None else 0.98 * loss_avg + 0.02 * l   # media mobile: smussa il "dente di sega"
        writer.add_scalar("loss/passo", l, step)
        writer.add_scalar("loss/media_mobile", loss_avg, step)
        writer.add_scalar("learning_rate", lr_sched.get_last_lr()[0], step)
        if step % 25 == 0 or step == 1:
            sec = (time.time() - t_start) / step
            eta_min = sec * (cfg.steps - step) / 60
            print(f"passo {step:5d}/{cfg.steps} | loss media {loss_avg:.4f} | {sec:.2f} s/passo | "
                  f"mancano ~{eta_min:.0f} min | VRAM picco {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
                  flush=True)

        if step % cfg.eval_every == 0 or step == cfg.steps:
            evaluate(step)
        if step % cfg.save_every == 0 or step == cfg.steps:
            save_lora(f"step_{step:05d}")
        if step % cfg.sample_every == 0 or step == cfg.steps:
            make_samples(step)
            print(f"  🖼️  immagini di prova: samples/step_{step:05d}.png", flush=True)

except KeyboardInterrupt:
    # Ctrl+C: non perdo il lavoro fatto
    print("\nInterrotto dall'utente: salvo i post-it attuali...")
    save_lora(f"interrupted_step_{step:05d}")

writer.close()
print(f"\nFatto in {(time.time() - t_start) / 60:.1f} minuti. Risultati in {RUN_DIR.relative_to(PATHS.root)}/")
