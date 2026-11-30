"""Modulo 0 - Verifica dell'ambiente GPU (ROCm su WSL2).

Uso:
    source .venv/bin/activate
    python scripts/00_check_env.py
"""

import os
import time

# Controllo le variabili d'ambiente PRIMA di importare torch: il runtime
# ROCm (HSA) le legge una sola volta, all'inizializzazione della GPU.
# os.environ è un dizionario; .get(chiave) restituisce None se manca
# (invece di sollevare KeyError come farebbe os.environ[chiave]).
for var in ("HSA_ENABLE_DXG_DETECTION", "ROCPROFILER_REGISTER_ENABLED"):
    print(f"{var:30s} = {os.environ.get(var)}")  # :30s = allinea a 30 caratteri

import torch  # noqa: E402  (import non in cima: voluto, vedi sopra)

from plant_lora.config import MODEL, PATHS  # funziona grazie a `pip install -e .`

print(f"\nPyTorch {torch.__version__} | HIP {torch.version.hip}")

# Su ROCm PyTorch riusa l'API "cuda": torch.cuda.* e il device "cuda"
# puntano alla GPU AMD. Il codice resta identico a quello per NVIDIA.
if not torch.cuda.is_available():
    raise SystemExit("❌ GPU non trovata: hai attivato il venv? (le variabili HSA sono lì)")

props = torch.cuda.get_device_properties(0)
vram_gib = props.total_memory / 2**30
print(f"GPU: {props.name} | arch {props.gcnArchName} | VRAM {vram_gib:.1f} GiB")
print(f"bf16 supportato: {torch.cuda.is_bf16_supported()}")

# --- Smoke test: moltiplicazione di matrici in bf16 sulla GPU ---------------
# I tensori nascono sulla CPU; device="cuda" li crea direttamente in VRAM
# (equivalente a torch.randn(...).to("cuda"), ma senza la copia intermedia).
dtype = getattr(torch, MODEL.dtype)  # "bfloat16" -> torch.bfloat16
n = 4096
a = torch.randn(n, n, device="cuda", dtype=dtype)
b = torch.randn(n, n, device="cuda", dtype=dtype)
print(f"\nTensore a: shape={tuple(a.shape)}, dtype={a.dtype}, device={a.device}")

# `with` apre un CONTEXT MANAGER: dentro il blocco PyTorch non registra
# il grafo per i gradienti (ci serve solo il risultato, non la backprop),
# risparmiando memoria. All'uscita dal blocco il comportamento torna normale.
with torch.no_grad():
    _ = a @ b                    # warm-up: la prima chiamata compila/seleziona i kernel
    torch.cuda.synchronize()     # la GPU è ASINCRONA: aspetto che finisca davvero
    t0 = time.perf_counter()
    for _ in range(20):
        c = a @ b                # "@" = moltiplicazione matriciale
    torch.cuda.synchronize()     # senza questo misurerei solo il tempo di "accodamento"
    dt = (time.perf_counter() - t0) / 20

tflops = 2 * n**3 / dt / 1e12    # una matmul n×n costa ~2·n³ operazioni
print(f"Matmul {n}x{n} bf16: {dt * 1e3:.2f} ms -> ~{tflops:.1f} TFLOPS")
print(f"VRAM allocata da PyTorch: {torch.cuda.memory_allocated() / 2**20:.0f} MiB")

print(f"\nModello scelto: {MODEL.model_id} @ {MODEL.resolution}px")
print(f"Cartella dati:  {PATHS.data_raw}")
print("✅ Ambiente pronto")
