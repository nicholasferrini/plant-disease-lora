"""Modulo 2 - Dentro FLUX.2 [klein]: i tre pezzi e lo spazio latente.

IDEA IN PAROLE SEMPLICI
    FLUX.2 è fatto di tre pezzi:
      1. VAE ("compressore"): trasforma la foto in una versione molto più piccola
         (lo SPAZIO LATENTE) e sa fare anche il contrario.
      2. Text encoder ("lettore"): trasforma la didascalia in numeri.
      3. Transformer ("pittore"): lavora SOLO nello spazio latente, guidato dai
         numeri del lettore. È l'unico pezzo che modificheremo con LoRA.

    Questo script li prende uno alla volta (per non riempire la VRAM) e ci fa
    vedere cosa succede ai dati. Le figure vanno in docs/module2/.

Uso:
    python scripts/03_explore_model.py
"""

import gc
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKLFlux2, Flux2KleinPipeline
from huggingface_hub import snapshot_download
from PIL import Image
from safetensors import safe_open
from transformers import AutoTokenizer, Qwen3ForCausalLM

from plant_lora.config import MODEL, PATHS

DEVICE = "cuda"
DTYPE = getattr(torch, MODEL.dtype)              # torch.bfloat16
FIG_DIR = PATHS.root / "docs" / "module2"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def vram(label: str) -> None:
    """Stampa quanta VRAM è occupata ora e il picco massimo raggiunto."""
    now = torch.cuda.memory_allocated() / 2**30
    peak = torch.cuda.max_memory_allocated() / 2**30
    print(f"   [VRAM {label}: ora {now:.2f} GiB, picco {peak:.2f} GiB]")


def free_gpu() -> None:
    """Libera la VRAM: dopo `del modello`, gc.collect() raccoglie gli oggetti
    non più usati ed empty_cache() restituisce la memoria alla GPU."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def to_tensor(img: Image.Image) -> torch.Tensor:
    """PIL (H, W, 3) 0..255  ->  tensore (1, 3, H, W) -1..1 (visto nel Modulo 1)."""
    t = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 127.5 - 1.0
    return t.unsqueeze(0)


def to_image(t: torch.Tensor) -> Image.Image:
    """Il contrario: tensore (1, 3, H, W) -1..1  ->  immagine PIL."""
    t = ((t[0].float().clamp(-1, 1) + 1) * 127.5).round().byte()   # clamp: taglia i valori fuori da -1..1
    return Image.fromarray(t.permute(1, 2, 0).cpu().numpy())


# snapshot_download restituisce la cartella locale del modello (già scaricato: niente download).
model_dir = snapshot_download(MODEL.model_id, ignore_patterns=["flux-2-klein-base-4b.safetensors"])

# =============================================================================
# 0) QUANTO SONO GRANDI I TRE PEZZI?
#    Contiamo i parametri leggendo solo l'"intestazione" dei file .safetensors:
#    lì c'è la forma di ogni tensore, senza caricare i numeri in memoria.
# =============================================================================
print("\n=== 0) Dimensioni dei tre pezzi ===")
for part in ("vae", "text_encoder", "transformer"):
    n_params = 0
    for file in sorted((Path(model_dir) / part).glob("*.safetensors")):
        with safe_open(str(file), framework="pt") as f:
            for key in f.keys():
                # get_slice legge solo la forma; np.prod moltiplica le dimensioni (es. 3x3x128x128)
                n_params += int(np.prod(f.get_slice(key).get_shape()))
    print(f"{part:13s} {n_params / 1e9:5.2f} miliardi di parametri "
          f"-> {n_params * 2 / 2**30:5.2f} GiB in bf16 (2 byte ciascuno)")

# =============================================================================
# 1) IL VAE: dalla foto allo spazio latente e ritorno
# =============================================================================
print("\n=== 1) VAE: la foto nello spazio latente ===")
# from_pretrained carica i pesi; subfolder dice quale dei tre pezzi.
# Usiamo float32 per il VAE: è piccolo e così la compressione è più precisa.
vae = AutoencoderKLFlux2.from_pretrained(model_dir, subfolder="vae", torch_dtype=torch.float32).to(DEVICE)
vae.eval()                         # modalità "uso", non "allenamento"
vram("VAE caricato")

example = PATHS.data_processed / "lora_train" / "downy_mildew_IMG_20240628_172435_cropped.png"
img = Image.open(example)
x = to_tensor(img).to(DEVICE)      # .to(DEVICE): copia il tensore dalla RAM alla VRAM
print(f"Foto come tensore:      {tuple(x.shape)}  = {x.numel():,} numeri")

with torch.no_grad():              # niente gradienti: qui non alleniamo nulla
    # encode restituisce una "distribuzione"; .mode() ne prende il valore più probabile
    z = vae.encode(x).latent_dist.mode()
    print(f"Latente (dal VAE):      {tuple(z.shape)}   = {z.numel():,} numeri  "
          f"-> {x.numel() / z.numel():.0f} volte più piccolo")

    x_rec = vae.decode(z).sample   # e ritorno: dal latente a una foto
vram("dopo encode+decode")

# Errore medio per pixel (in una scala 0..255): quanto si perde comprimendo?
err = (x_rec.clamp(-1, 1) - x).abs().mean().item() * 127.5
print(f"Errore medio di ricostruzione: {err:.1f} livelli di colore su 255")

# Figura: originale | ricostruita | differenza (amplificata x5 per vederla)
diff = ((x_rec.clamp(-1, 1) - x).abs() * 5 - 1).clamp(-1, 1)
canvas = Image.new("RGB", (768 * 3, 768))
for i, t in enumerate([x, x_rec, diff]):
    canvas.paste(to_image(t), (768 * i, 0))
canvas.save(FIG_DIR / "vae_originale_ricostruita_differenza.jpg", quality=90)

# Figura: come "appaiono" 8 dei canali latenti (ognuno è una piccola immagine in scala di grigi)
ch = z[0, :8].float()
ch = (ch - ch.amin(dim=(1, 2), keepdim=True)) / (ch.amax(dim=(1, 2), keepdim=True) - ch.amin(dim=(1, 2), keepdim=True))
grid = Image.new("L", (z.shape[-1] * 8, z.shape[-2]))
for i in range(8):
    grid.paste(Image.fromarray((ch[i] * 255).byte().cpu().numpy()), (z.shape[-1] * i, 0))
grid.resize((grid.width * 3, grid.height * 3), Image.NEAREST).save(FIG_DIR / "latente_8_canali.png")

# Come il "pittore" riceve il latente: blocchi 2x2 diventano "token" (pezzetti), poi normalizzati.
# Sono funzioni della pipeline di diffusers: le riusiamo per essere identici a lei.
zp = Flux2KleinPipeline._patchify_latents(z)
mean = vae.bn.running_mean.view(1, -1, 1, 1)
std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps)
zp = (zp - mean) / std             # normalizzazione: media ~0, deviazione ~1 (il pittore lavora meglio così)
tokens = Flux2KleinPipeline._pack_latents(zp)
print(f"Latente a blocchi 2x2:  {tuple(zp.shape)}")
print(f"Come lo vede il pittore: {tuple(tokens.shape)} = {tokens.shape[1]} token da {tokens.shape[2]} numeri")
print(f"   media {tokens.mean():.2f}, deviazione {tokens.std():.2f}")

del vae, x, x_rec, z, zp, tokens   # `del` cancella i riferimenti: la memoria si può liberare
free_gpu()

# =============================================================================
# 2) IL TEXT ENCODER: dalla didascalia ai numeri
# =============================================================================
print("\n=== 2) Text encoder: la didascalia diventa numeri ===")
tokenizer = AutoTokenizer.from_pretrained(model_dir, subfolder="tokenizer")
caption = example.with_suffix(".txt").read_text()
pieces = tokenizer.tokenize(caption)          # il testo spezzato in "token" (pezzi di parole)
print(f"Didascalia: {caption}")
print(f"{len(pieces)} token, i primi 12: {pieces[:12]}")
print("   (la 'Ġ' indica uno spazio prima del pezzo; parole rare come 'zldvine' si spezzano)")

text_encoder = Qwen3ForCausalLM.from_pretrained(model_dir, subfolder="text_encoder", torch_dtype=DTYPE).to(DEVICE)
text_encoder.eval()
vram("text encoder caricato")

with torch.no_grad():
    # Usiamo la stessa funzione della pipeline: prende 3 strati interni del "lettore" e li affianca.
    emb = Flux2KleinPipeline._get_qwen3_prompt_embeds(text_encoder, tokenizer, caption, device=DEVICE)
vram("dopo la lettura")
print(f"Embedding della didascalia: {tuple(emb.shape)} -> (batch, token, numeri per token)")
print(f"   sempre {emb.shape[1]} token: la frase viene 'allungata' con token vuoti (padding)")
print(f"   peso su disco: {emb.numel() * 2 / 2**20:.1f} MiB in bf16")
print("Abbiamo solo 2 didascalie diverse (sana / malata): basterà calcolarle UNA volta.")

del text_encoder, emb
free_gpu()
print(f"\nFigure salvate in {FIG_DIR.relative_to(PATHS.root)}/")
