"""Pagina web per seguire la generazione del dataset sintetico (come TensorBoard per l'allenamento).

IDEA IN PAROLE SEMPLICI
    Un piccolo "sito" che gira sul tuo PC (localhost) e mostra:
      - quante immagini sono pronte e quanto manca (letto dal log della generazione)
      - le ultime immagini generate, malate e sane
    La pagina si aggiorna da sola ogni 20 secondi. Non usa la scheda video: non
    rallenta la generazione.

Uso:
    python scripts/watch_generation.py            -> poi apri http://localhost:8008
"""

import argparse
import html
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

from plant_lora.config import PATHS

parser = argparse.ArgumentParser()
parser.add_argument("--name", default="pilot_r16")
parser.add_argument("--total", type=int, default=700)
parser.add_argument("--port", type=int, default=8008)
parser.add_argument("--show", type=int, default=12, help="quante immagini recenti per classe")
args = parser.parse_args()

IMG_DIR = PATHS.root / "data" / "synthetic" / args.name
LOG = PATHS.root / "outputs" / "logs" / f"generate_{args.name}.log"
LABELS = {"downy_mildew": "Peronospora", "healthy": "Sane"}


def last_progress_line() -> str:
    """L'ultima riga del log che contiene 's/immagine' (velocità e tempo mancante)."""
    if not LOG.exists():
        return "log non trovato"
    lines = [l.strip() for l in LOG.read_text(errors="ignore").splitlines() if "s/immagine" in l or "Fatto" in l]
    return lines[-1] if lines else "in avvio..."


def page() -> str:
    files = sorted(IMG_DIR.glob("*.png"), key=lambda p: p.stat().st_mtime)   # dalla più vecchia alla più nuova
    n = len(files)
    pct = 100 * n / args.total
    sections = []
    for label, title in LABELS.items():
        mine = [f for f in files if f.name.startswith(label)]
        recent = mine[-args.show:][::-1]                                     # le ultime, la più nuova per prima
        imgs = "".join(f'<figure><img src="/img/{f.name}" loading="lazy"><figcaption>{html.escape(f.stem)}'
                       f'</figcaption></figure>' for f in recent)
        sections.append(f"<h2>{title}: {len(mine)} / {args.total // 2}</h2><div class=grid>{imgs or '<p>nessuna ancora</p>'}</div>")
    return f"""<!doctype html><html lang=it><head><meta charset=utf-8>
<meta http-equiv=refresh content=20><title>Generazione {n}/{args.total}</title>
<style>
 body{{font-family:system-ui,sans-serif;margin:24px;background:#f6f7f4;color:#1d241c}}
 .bar{{height:22px;background:#dde3d8;border-radius:11px;overflow:hidden;max-width:720px}}
 .bar div{{height:100%;width:{pct:.1f}%;background:#4b7a3c}}
 .grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:10px}}
 figure{{margin:0}} img{{width:100%;border-radius:6px;display:block}}
 figcaption{{font-size:12px;color:#5b6657;margin-top:3px}}
 code{{background:#e8ece4;padding:2px 6px;border-radius:4px}}
</style></head><body>
<h1>Dataset sintetico <code>{html.escape(args.name)}</code></h1>
<p><b>{n} / {args.total}</b> immagini ({pct:.1f}%)</p><div class=bar><div></div></div>
<p>Ultimo aggiornamento della generazione: <code>{html.escape(last_progress_line())}</code></p>
<p style="color:#5b6657">La pagina si aggiorna da sola ogni 20 secondi. Ultime immagini per prime.</p>
{''.join(sections)}
</body></html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/img/"):
            name = unquote(self.path[5:])
            path = IMG_DIR / name
            # Sicurezza: servo solo file .png che stanno DAVVERO nella cartella delle immagini
            if "/" in name or not path.is_file() or path.suffix != ".png":
                self.send_error(404)
                return
            body, ctype = path.read_bytes(), "image/png"
        else:
            body, ctype = page().encode(), "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):        # niente riga nel terminale per ogni richiesta
        pass


print(f"Apri http://localhost:{args.port}  (Ctrl+C per fermare)", flush=True)
ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
