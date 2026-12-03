"""Modulo 6, passo 3 - Frasi NEUTRE per la malattia (contro la "caricatura").

IDEA IN PAROLE SEMPLICI
    Le foglie malate generate avevano sintomi GRAVI e tutti simili, mentre quelle vere
    hanno quasi sempre sintomi LIEVI (poche macchioline). Abbassare la guidance non
    cambiava nulla (docs/module6/confronto_guidance.jpg).

    Sospetto: la frase "downy mildew ... yellow oily spots and brown necrotic lesions"
    usa parole che il modello conosce già, e la sua idea è la foglia malata "da
    manuale", molto rovinata. La LoRA non riesce a correggere quell'idea.

    Rimedio: per le malate usiamo una parola INVENTATA ("zldpx") al posto della
    descrizione. Il modello non ne sa niente, quindi deve imparare SOLO dalle nostre
    foto che aspetto ha la malattia (lieve e varia, come nella realtà).
    La frase delle sane resta IDENTICA a prima: cambia una cosa sola.

    Servono solo nuovi embedding: i latenti delle foto non dipendono dalla frase,
    quindi quelli già calcolati (script 04) restano validi.

RISULTATO
    data/cache/text_embeddings_neutral.safetensors -> "healthy", "downy_mildew", "empty"

Uso:
    python scripts/10_neutral_embeddings.py
    python scripts/06_train_lora.py --run_name neutral_r16 --embeddings text_embeddings_neutral
"""

import torch
from diffusers import Flux2KleinPipeline
from huggingface_hub import snapshot_download
from safetensors.torch import save_file
from transformers import AutoTokenizer, Qwen3ForCausalLM

from plant_lora.config import MODEL, PATHS

DEVICE = "cuda"
DTYPE = getattr(torch, MODEL.dtype)
TRIGGER = "zldvine"
DISEASE_WORD = "zldpx"          # parola inventata: nessuna idea già pronta nel modello

# La frase delle sane la rileggo da un .txt dello script 02: identica per costruzione.
healthy = next((PATHS.data_processed / "lora_train").glob("healthy_*.txt")).read_text()
CAPTIONS = {
    "healthy": healthy,
    "downy_mildew": f"{TRIGGER} photo, close-up of a grapevine leaf on the vine, {DISEASE_WORD}, "
                    "vineyard, natural daylight",
    "empty": "",
}

model_dir = snapshot_download(MODEL.model_id, ignore_patterns=["flux-2-klein-base-4b.safetensors"])
tokenizer = AutoTokenizer.from_pretrained(model_dir, subfolder="tokenizer")
text_encoder = Qwen3ForCausalLM.from_pretrained(model_dir, subfolder="text_encoder", torch_dtype=DTYPE).to(DEVICE)
text_encoder.eval()

embeds = {}
with torch.no_grad():
    for name, text in CAPTIONS.items():
        e = Flux2KleinPipeline._get_qwen3_prompt_embeds(text_encoder, tokenizer, text, device=DEVICE)
        embeds[name] = e.to(DTYPE).cpu().contiguous()
        print(f"{name:13s} {tuple(e.shape)}  <- {text!r}")

out = PATHS.data_cache / "text_embeddings_neutral.safetensors"
save_file(embeds, out)
print(f"Salvato {out.relative_to(PATHS.root)}")
