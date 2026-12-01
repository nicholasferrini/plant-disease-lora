"""Configurazione centrale del progetto.

Perché un file di config unico?
    Percorsi, nome del modello e iperparametri NON devono essere sparsi
    "hard-coded" in ogni script: se domani passiamo da FLUX.2 a SDXL,
    cambiamo UNA riga qui e tutti gli script la vedono.

Nota: qui NON importiamo torch di proposito. Importare torch costa ~1-2 s
e inizializza il runtime GPU: un file di config deve essere leggero.
Per questo il dtype è una stringa ("bfloat16"), convertita in torch.bfloat16
solo dove serve davvero (con getattr(torch, MODEL.dtype)).
"""

# `dataclass` è un DECORATORE: una funzione che riceve la classe sotto di sé
# e la "potenzia" generando automaticamente __init__, __repr__ e __eq__
# a partire dagli attributi annotati con il tipo (nome: tipo = default).
from dataclasses import dataclass
from pathlib import Path

# Path(__file__)  -> percorso di QUESTO file (src/plant_lora/config.py)
# .resolve()      -> lo rende assoluto (niente "../" ambigui)
# .parents[0]     -> src/plant_lora,  .parents[1] -> src,  .parents[2] -> radice
# Così i percorsi funzionano da qualunque cartella lanci lo script.
PROJECT_ROOT = Path(__file__).resolve().parents[2]


# frozen=True rende l'oggetto immutabile: PATHS.data_raw = ... solleva errore.
# Utile per i percorsi, che non devono cambiare a metà esecuzione.
@dataclass(frozen=True)
class Paths:
    root: Path = PROJECT_ROOT
    # L'operatore "/" tra Path è sovraccaricato: costruisce percorsi in modo
    # portabile (niente concatenazioni di stringhe con "/" o "\\").
    data_raw: Path = PROJECT_ROOT / "data" / "raw"              # immagini originali, intoccabili
    data_processed: Path = PROJECT_ROOT / "data" / "processed"  # immagini ritagliate + caption .txt
    data_cache: Path = PROJECT_ROOT / "data" / "cache"          # latenti VAE ed embedding testo precalcolati
    checkpoints: Path = PROJECT_ROOT / "outputs" / "checkpoints"  # pesi LoRA salvati (.safetensors)
    samples: Path = PROJECT_ROOT / "outputs" / "samples"          # immagini generate per valutazione


@dataclass(frozen=True)
class ModelConfig:
    # Versione "base" (NON distillata) da 4B: è quella giusta per il fine-tuning.
    # La versione distillata (FLUX.2-klein-4B) genera in ~4 step ma è
    # "cristallizzata" dalla distillazione e si allena male.
    model_id: str = "black-forest-labs/FLUX.2-klein-base-4B"
    # Piano B se FLUX.2 desse problemi su ROCm/gfx1201.
    fallback_model_id: str = "stabilityai/stable-diffusion-xl-base-1.0"
    dtype: str = "bfloat16"   # RDNA4 supporta bf16 nativamente
    resolution: int = 768     # partiamo da 768 px: 1024 sui 16 GB è al limite


@dataclass(frozen=True)
class LoraSettings:
    # Rango r: quanto è "spesso" il post-it. Più alto = impara più dettagli,
    # ma più parametri, più memoria e più rischio di imparare a memoria le foto.
    rank: int = 16
    # Alpha: il "volume" del post-it. L'effetto viene moltiplicato per alpha / rank:
    # con alpha = rank il fattore è 1 (punto di partenza standard).
    alpha: int = 16
    # Dove attaccare i post-it: espressione regolare sui NOMI dei layer del pittore.
    # - blocchi "doppi" (5): le proiezioni dell'attenzione per immagine (to_q/k/v/out)
    #   e per testo (add_q/k/v_proj, to_add_out)
    # - blocchi "singoli" (20): la proiezione unica to_qkv_mlp_proj e l'uscita attn.to_out
    target_modules: str = (
        r".*transformer_blocks\.\d+\.attn\.(to_q|to_k|to_v|to_out\.0|add_q_proj|add_k_proj|add_v_proj|to_add_out)"
        r"|.*single_transformer_blocks\.\d+\.attn\.(to_qkv_mlp_proj|to_out)"
    )


# Istanze "globali" pronte all'uso: from plant_lora.config import PATHS, MODEL, LORA
PATHS = Paths()
MODEL = ModelConfig()
LORA = LoraSettings()
