"""Modulo 3 - Attaccare i "post-it" LoRA al pittore e controllare che tutto torni.

IDEA IN PAROLE SEMPLICI
    Ogni layer "lineare" del pittore è una grande tabella di numeri W
    (es. 3072 x 3072 = 9,4 milioni di numeri). Allenarla tutta costa troppo.

    LoRA lascia W CONGELATA e le affianca due tabelle sottili:
        A: (r x 3072)   e   B: (3072 x r)      con r piccolo (16)
    Il layer diventa:   uscita = W·x  +  (alpha/r) · B·A·x
    A e B insieme hanno 2 x 3072 x 16 = 98.304 numeri: ~1% di W.

    All'inizio B è tutta ZERO: quindi B·A·x = 0 e il pittore si comporta
    ESATTAMENTE come prima. L'allenamento "accende" piano piano il post-it.
    Questo script lo verifica: stessa uscita prima e dopo aver attaccato LoRA.

Uso:
    python scripts/05_setup_lora.py
"""

import torch
from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel
from huggingface_hub import snapshot_download
from peft import LoraConfig
from safetensors.torch import load_file

from plant_lora.config import LORA, MODEL, PATHS

DEVICE = "cuda"
DTYPE = getattr(torch, MODEL.dtype)
model_dir = snapshot_download(MODEL.model_id, ignore_patterns=["flux-2-klein-base-4b.safetensors"])


def gib(n_bytes: float) -> str:
    return f"{n_bytes / 2**30:.2f} GiB"


# --- 1) Carico il pittore sulla GPU e lo congelo ---------------------------
transformer = Flux2Transformer2DModel.from_pretrained(model_dir, subfolder="transformer", torch_dtype=DTYPE)
transformer.to(DEVICE)
# requires_grad_(False): "non calcolare correzioni per questi numeri". Il pittore originale
# non verrà mai modificato. (Il trattino basso finale = modifica l'oggetto sul posto.)
transformer.requires_grad_(False)
print(f"Pittore caricato: VRAM {gib(torch.cuda.memory_allocated())}")

# --- 2) Un input vero, preso dalla cache del Modulo 2 ------------------------
cache = load_file(PATHS.data_cache / "latents.safetensors")
emb = load_file(PATHS.data_cache / "text_embeddings.safetensors")["downy_mildew"].to(DEVICE)
lat = cache["latents"][:1].to(DEVICE)               # [:1] = solo la prima foto, ma tengo l'asse batch

# Il pittore vuole i token "in fila" (1, 2304, 128) e le loro "coordinate" (dove sta ogni token)
tokens = Flux2KleinPipeline._pack_latents(lat)
img_ids = Flux2KleinPipeline._prepare_latent_ids(lat).to(DEVICE)
txt_ids = Flux2KleinPipeline._prepare_text_ids(emb).to(DEVICE)
t = torch.tensor([0.5], device=DEVICE, dtype=DTYPE)    # "quanto rumore": 0.5 = metà


def run() -> torch.Tensor:
    """Un passaggio del pittore (forward pass) senza gradienti."""
    with torch.no_grad():
        return transformer(hidden_states=tokens, encoder_hidden_states=emb, timestep=t,
                           img_ids=img_ids, txt_ids=txt_ids, return_dict=False)[0]


before = run()
print(f"Uscita del pittore: {tuple(before.shape)}  (stessa forma dei token in ingresso)")

# --- 3) Attacco LoRA --------------------------------------------------------
lora_config = LoraConfig(
    r=LORA.rank,
    lora_alpha=LORA.alpha,
    init_lora_weights="gaussian",          # A: numeri casuali piccoli, B: zeri
    target_modules=LORA.target_modules,
)
transformer.add_adapter(lora_config)       # funzione di diffusers che usa la libreria peft

# Conto i parametri: .numel() = quanti numeri ha un tensore
total = sum(p.numel() for p in transformer.parameters())
trainable = [p for p in transformer.parameters() if p.requires_grad]
n_train = sum(p.numel() for p in trainable)
n_layers = sum(1 for n, _ in transformer.named_modules() if n.endswith("lora_A"))
print(f"\nLoRA attaccata a {n_layers} layer (rank {LORA.rank}, alpha {LORA.alpha})")
print(f"Parametri totali:       {total / 1e9:.3f} miliardi")
print(f"Parametri allenabili:   {n_train / 1e6:.1f} milioni = {100 * n_train / total:.2f}% del totale")
print(f"File LoRA finale (bf16): ~{n_train * 2 / 2**20:.0f} MiB")
print(f"VRAM dopo LoRA: {gib(torch.cuda.memory_allocated())}")

# Guardo dentro un layer con LoRA: named_modules() elenca tutti i sotto-pezzi con il loro nome
name = "transformer_blocks.0.attn.to_q"
layer = dict(transformer.named_modules())[name]
print(f"\nEsempio: {name}")
print(f"  W originale (congelato): {tuple(layer.base_layer.weight.shape)}")
print(f"  lora_A (allenabile):     {tuple(layer.lora_A['default'].weight.shape)}")
print(f"  lora_B (allenabile):     {tuple(layer.lora_B['default'].weight.shape)}  "
      f"tutta a zero? {bool((layer.lora_B['default'].weight == 0).all())}")

# --- 4) La prova: con B = 0 l'uscita deve essere identica -------------------
after = run()
diff = (after - before).abs().max().item()
print(f"\nDifferenza massima tra uscita prima e dopo LoRA: {diff}")
print("✅ LoRA all'inizio non cambia nulla: è pronta per essere allenata" if diff == 0
      else "⚠️ l'uscita è cambiata: qualcosa non va")
print(f"Picco VRAM di tutto lo script: {gib(torch.cuda.max_memory_allocated())}")
