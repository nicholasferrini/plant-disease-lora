"""Modulo 2, passo 2 - Precalcolare latenti ed embedding (una volta sola).

IDEA IN PAROLE SEMPLICI
    Durante l'allenamento il compressore (VAE) e il lettore (text encoder) NON
    cambiano mai: daranno sempre lo stesso risultato per la stessa foto e la
    stessa frase. Quindi facciamo il loro lavoro ADESSO, una volta, e salviamo i
    risultati su disco. Durante l'allenamento sulla GPU servirà solo il pittore.

    Salviamo anche la versione SPECCHIATA di ogni foto (sinistra <-> destra):
    una foglia specchiata è ancora una foglia realistica, e così il pittore vede
    il doppio delle varianti senza bisogno di nuove foto ("data augmentation").

RISULTATO (in data/cache/)
    latents.safetensors        -> (train) "latents" e "latents_flip": (N, 128, 48, 48)
                                  già nel formato del pittore (blocchi 2x2 + normalizzati)
                                  "labels": (N,) 0 = sana, 1 = peronospora
    latents_val.safetensors    -> stessa cosa per le foto di validazione
    *_index.csv                -> riga i del tensore = quale file
    text_embeddings.safetensors -> "healthy", "downy_mildew", "empty": (1, 512, 7680) ciascuno

Uso:
    python scripts/04_cache_latents_embeddings.py
"""

import csv
import gc

import torch
from diffusers import AutoencoderKLFlux2, Flux2KleinPipeline
from huggingface_hub import snapshot_download
from PIL import Image
from safetensors.torch import save_file
from transformers import AutoTokenizer, Qwen3ForCausalLM

from plant_lora.config import MODEL, PATHS

DEVICE = "cuda"
DTYPE = getattr(torch, MODEL.dtype)
BATCH = 4                                  # quante foto comprimere insieme sulla GPU
SRC_DIR = PATHS.data_processed / "lora_train"
PATHS.data_cache.mkdir(parents=True, exist_ok=True)
LABEL_IDS = {"healthy": 0, "downy_mildew": 1}

# Leggo le didascalie dai .txt creati dallo script 02: così sono identiche per costruzione.
CAPTIONS = {}
for label in LABEL_IDS:
    # leggo la didascalia dal primo .txt di quella classe (sono tutte uguali per classe)
    CAPTIONS[label] = next(SRC_DIR.glob(f"{label}_*.txt")).read_text()

model_dir = snapshot_download(MODEL.model_id, ignore_patterns=["flux-2-klein-base-4b.safetensors"])


def to_tensor(img: Image.Image) -> torch.Tensor:
    """PIL 0..255 (H, W, 3) -> tensore -1..1 (3, H, W)."""
    t = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8)
    t = t.view(img.height, img.width, 3).permute(2, 0, 1)
    return t.float() / 127.5 - 1.0


# =============================================================================
# 1) LATENTI: ogni foto -> compressore -> formato del pittore
# =============================================================================
# bf16: sulla RX 9070 XT è ~13 volte più veloce di float32 con qualità equivalente (misurato).
# La prima chiamata è lenta (1-2 minuti): ROCm cerca il metodo di calcolo più veloce e lo ricorda.
vae = AutoencoderKLFlux2.from_pretrained(model_dir, subfolder="vae", torch_dtype=DTYPE).to(DEVICE)
vae.eval()
bn_mean = vae.bn.running_mean.view(1, -1, 1, 1)
bn_std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps)


def encode(x: torch.Tensor) -> torch.Tensor:
    """(B, 3, 768, 768) -> (B, 128, 48, 48): comprimi, blocchi 2x2, normalizza."""
    z = vae.encode(x).latent_dist.mode()
    z = Flux2KleinPipeline._patchify_latents(z)
    return (z - bn_mean) / bn_std


def cache_folder(src_dir, out_name: str) -> None:
    """Comprime tutte le foto di una cartella e salva latenti, specchiati ed etichette."""
    files = sorted(src_dir.glob("*.png"))
    all_lat, all_flip, all_labels = [], [], []
    with torch.no_grad():
        # range(0, N, BATCH) = 0, 4, 8, ... : prendo le foto a gruppi di 4
        for start in range(0, len(files), BATCH):
            chunk = files[start:start + BATCH]            # "slicing": gli elementi da start a start+4
            # torch.stack mette insieme 4 tensori (3, H, W) in uno solo (4, 3, H, W)
            x = torch.stack([to_tensor(Image.open(f).convert("RGB")) for f in chunk]).to(DEVICE, DTYPE)
            all_lat.append(encode(x).to(DTYPE).cpu())                       # .cpu(): torno in RAM
            all_flip.append(encode(torch.flip(x, dims=[3])).to(DTYPE).cpu())  # dims=[3] = asse larghezza
            all_labels += [LABEL_IDS[f.name.rsplit("_IMG", 1)[0]] for f in chunk]
            if start % 100 == 0:
                print(f"  {out_name}: {start}/{len(files)}", flush=True)   # flush: stampa subito

    # torch.cat unisce la lista di blocchi (4, ...) in un unico tensore (N, ...)
    latents = torch.cat(all_lat)
    labels = torch.tensor(all_labels)
    save_file({"latents": latents, "latents_flip": torch.cat(all_flip), "labels": labels},
              PATHS.data_cache / f"{out_name}.safetensors")
    with open(PATHS.data_cache / f"{out_name}_index.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "file", "label"])
        for i, (file, lab) in enumerate(zip(files, all_labels)):   # zip: scorre due liste in parallelo
            w.writerow([i, file.name, lab])
    print(f"{out_name}: {tuple(latents.shape)} | sane {(labels == 0).sum().item()}, "
          f"peronospora {(labels == 1).sum().item()}")


cache_folder(SRC_DIR, "latents")                                   # train
cache_folder(PATHS.data_processed / "lora_val", "latents_val")      # validazione

del vae
gc.collect()
torch.cuda.empty_cache()

# =============================================================================
# 2) EMBEDDING: le 2 didascalie + la frase vuota
#    La frase vuota serve al trucco del Modulo 4 (a volte si allena "senza frase").
# =============================================================================
tokenizer = AutoTokenizer.from_pretrained(model_dir, subfolder="tokenizer")
text_encoder = Qwen3ForCausalLM.from_pretrained(model_dir, subfolder="text_encoder", torch_dtype=DTYPE).to(DEVICE)
text_encoder.eval()

embeds = {}
with torch.no_grad():
    for name, text in {**CAPTIONS, "empty": ""}.items():   # {**a, ...}: unisce due dizionari
        e = Flux2KleinPipeline._get_qwen3_prompt_embeds(text_encoder, tokenizer, text, device=DEVICE)
        embeds[name] = e.to(DTYPE).cpu().contiguous()       # contiguous: memoria ordinata, richiesto per salvare
        print(f"Embedding '{name}': {tuple(e.shape)}")

save_file(embeds, PATHS.data_cache / "text_embeddings.safetensors")
print(f"\nSalvato tutto in {PATHS.data_cache.relative_to(PATHS.root)}/")
