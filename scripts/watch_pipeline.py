"""Pagina web per seguire la pipeline "LoRA con frase neutra" (scripts/run_neutral_pipeline.sh).

IDEA IN PAROLE SEMPLICI
    Un piccolo sito sul tuo PC (localhost) che mostra, aggiornandosi da solo:
      - a che passo è la pipeline (1-7) e a che ora è iniziato ognuno
      - l'allenamento: passo attuale e le immagini di prova, NUOVA LoRA accanto alla VECCHIA
      - la generazione: quante immagini, e le ultime malate nuove sopra le vecchie con lo
        STESSO seed (così si vede subito se i sintomi sono più lievi)
      - i risultati dei test, nuova LoRA contro vecchia, appena sono pronti
    Non usa la scheda video: non rallenta niente.

Uso:
    python scripts/watch_pipeline.py          -> poi apri http://localhost:8008
"""

import argparse
import html
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

from plant_lora.config import PATHS

parser = argparse.ArgumentParser()
parser.add_argument("--run", default="neutral_r16")
parser.add_argument("--old", default="pilot_r16")
parser.add_argument("--port", type=int, default=8008)
parser.add_argument("--show", type=int, default=8)
args = parser.parse_args()

ROOT, LOGS, DOCS = PATHS.root, PATHS.root / "outputs" / "logs", PATHS.root / "docs" / "module6"
# Le sole cartelle da cui la pagina può servire immagini
FOLDERS = {
    "new": ROOT / "data" / "synthetic" / args.run,
    "old": ROOT / "data" / "synthetic" / args.old,
    "snew": ROOT / "outputs" / "runs" / args.run / "samples",
    "sold": ROOT / "outputs" / "runs" / args.old / "samples",
    "docs": DOCS,
}
STEPS = ["embedding frasi neutre", "allenamento LoRA", "genero 350 malate", "griglia di confronto",
         "test consorzio (solo malate sintetiche)", "genero 350 sane", "test consorzio (sane + malate sintetiche)"]


def read(path) -> str:
    return path.read_text(errors="ignore") if path.exists() else ""


def last_line(path, pattern) -> str:
    lines = [l.strip() for l in read(path).splitlines() if re.search(pattern, l)]
    return lines[-1] if lines else ""


def img(folder, name, caption="") -> str:
    return (f'<figure><img src="/f/{folder}/{html.escape(name)}" loading="lazy">'
            f'<figcaption>{html.escape(caption or name)}</figcaption></figure>')


def section_steps() -> str:
    log = read(LOGS / "pipeline_neutral.log")
    started = {int(m.group(2)): m.group(1) for m in re.finditer(r"=== (\d\d:\d\d) \| (\d)/7", log)}
    finished = "PIPELINE FINITA" in log
    crashed = "Traceback" in log or "Error" in log
    current = max(started) if started else 0
    rows = []
    for i, name in enumerate(STEPS, 1):
        if i < current or (finished and i in started):
            state, cls = "✓ fatto", "done"
        elif i == current:
            state, cls = ("✗ errore" if crashed else "⏳ in corso"), ("err" if crashed else "now")
        else:
            state, cls = "in attesa", "wait"
        rows.append(f"<tr class={cls}><td>{i}</td><td>{name}</td><td>{started.get(i, '')}</td><td>{state}</td></tr>")
    head = "✅ Pipeline finita" if finished else ("❌ Si è fermata per un errore" if crashed else "Pipeline in corso")
    return f"<h2>{head}</h2><table><tr><th>#</th><th>Passo</th><th>Inizio</th><th>Stato</th></tr>{''.join(rows)}</table>"


def section_training() -> str:
    line = last_line(LOGS / f"train_{args.run}.log", r"passo\s+\d+/") or "non ancora iniziato"
    m = re.search(r"passo\s+(\d+)/(\d+)", line)
    pct = 100 * int(m.group(1)) / int(m.group(2)) if m else 0
    samples = sorted(FOLDERS["snew"].glob("step_*.png"))
    figs = ""
    if samples:
        last = samples[-1].name
        figs = img("snew", last, f"NUOVA LoRA, {last}")
        if (FOLDERS["sold"] / last).exists():
            figs += img("sold", last, f"VECCHIA LoRA, {last}")
    return (f"<h2>Allenamento LoRA <code>{args.run}</code></h2>"
            f"<div class=bar><div style='width:{pct:.1f}%'></div></div><p><code>{html.escape(line)}</code></p>"
            f"<p class=note>Immagini di prova (2 malate, 2 sane), ogni 500 passi. Stesso seed della vecchia LoRA.</p>"
            f"<div class=wide>{figs or '<p>ancora nessuna (la prima arriva al passo 500)</p>'}</div>")


def section_generation() -> str:
    files = sorted(FOLDERS["new"].glob("*_s*.png"), key=lambda p: p.stat().st_mtime)
    out = [f"<h2>Generazione <code>{args.run}</code></h2>"]
    for label, title, log in [("downy_mildew", "Malate", "malate"), ("healthy", "Sane", "sane")]:
        mine = [f for f in files if f.name.startswith(label)]
        line = last_line(LOGS / f"generate_{args.run}_{log}.log", r"s/immagine|Fatto")
        out.append(f"<h3>{title}: {len(mine)} / 350</h3><div class=bar><div style='width:{100 * len(mine) / 350:.1f}%'>"
                   f"</div></div><p><code>{html.escape(line)}</code></p>")
        recent = mine[-args.show:][::-1]
        if recent:
            new = "".join(img("new", f.name, f"nuova {f.stem}") for f in recent)
            old = "".join(img("old", f.name, f"vecchia {f.stem}") for f in recent if (FOLDERS["old"] / f.name).exists())
            out.append(f"<div class=grid>{new}</div><p class=note>Le stesse con la vecchia LoRA:</p><div class=grid>{old}</div>")
    if (DOCS / "confronto_neutra.jpg").exists():
        out.append("<h3>Griglia: vecchia LoRA / nuova LoRA / foto vere</h3>" + img("docs", "confronto_neutra.jpg"))
    return "".join(out)


def totals(md_path) -> dict:
    """Dalla tabella dei risultati: {condizione: 'sens | spec | acc. bil.'} per l'esame Totale."""
    res = {}
    for l in read(md_path).splitlines():
        cells = [c.strip() for c in l.strip("|").split("|")]
        if len(cells) == 5 and cells[0] == "Totale":
            res[cells[1]] = cells[2:]
    return res


def section_results() -> str:
    rows = []
    for suffix, title in [("", "solo malate sintetiche"), ("_sintsane", "sane + malate sintetiche")]:
        for n in (10, 25, 50):
            new = totals(DOCS / f"risultati_{args.run}_malate{n}{suffix}.md")
            old = totals(DOCS / f"risultati_{args.old}_malate{n}{suffix}.md")
            if not new:
                continue
            for label, d in [("A: solo vere", new), (f"B vecchia LoRA", old), ("B NUOVA LoRA", new), ("D: senza LoRA", new)]:
                key = {"A: solo vere": "A: solo vere", "D: senza LoRA": "D: vere + sint. senza LoRA"}.get(label, "B: vere + sintetiche")
                v = d.get(key, ["", "", ""])
                cls = " class=hl" if "NUOVA" in label else ""
                rows.append(f"<tr{cls}><td>{title}</td><td>{n}</td><td>{label}</td><td>{v[0]}</td><td>{v[1]}</td><td><b>{v[2]}</b></td></tr>")
    if not rows:
        return "<h2>Risultati</h2><p>Ancora nessuno: arrivano dopo la generazione delle malate.</p>"
    return ("<h2>Risultati (esame Totale, media ± dev. std su 20 seed)</h2>"
            "<table><tr><th>Sintetiche</th><th>Malate vere</th><th>Gruppo</th><th>sensibilità</th>"
            "<th>specificità</th><th>acc. bilanciata</th></tr>" + "".join(rows) + "</table>"
            "<p class=note>La riga da guardare è la sensibilità di B NUOVA contro B vecchia: "
            "le nuove malate fanno trovare più foglie malate vere?</p>")


def page() -> str:
    return f"""<!doctype html><html lang=it><head><meta charset=utf-8>
<meta http-equiv=refresh content=30><title>Pipeline {args.run}</title>
<style>
 body{{font-family:system-ui,sans-serif;margin:24px;background:#f6f7f4;color:#1d241c;max-width:1500px}}
 .bar{{height:18px;background:#dde3d8;border-radius:9px;overflow:hidden;max-width:720px}}
 .bar div{{height:100%;background:#4b7a3c}}
 .grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:8px}}
 .wide{{display:grid;grid-template-columns:repeat(auto-fill,minmax(520px,1fr));gap:12px}}
 figure{{margin:0}} img{{width:100%;border-radius:6px;display:block}}
 figcaption{{font-size:12px;color:#5b6657;margin-top:3px}}
 code{{background:#e8ece4;padding:2px 6px;border-radius:4px}}
 table{{border-collapse:collapse;margin:8px 0}} td,th{{padding:5px 12px;border-bottom:1px solid #dde3d8;text-align:left}}
 tr.done td{{color:#5b6657}} tr.now td{{font-weight:600;background:#e6f0df}} tr.err td{{background:#f6dcdc}}
 tr.wait td{{color:#9aa395}} tr.hl td{{background:#e6f0df}}
 .note{{color:#5b6657;font-size:14px}} h2{{margin-top:36px}}
</style></head><body>
<h1>LoRA con frase neutra: avanzamento</h1>
<p class=note>Si aggiorna da sola ogni 30 secondi.</p>
{section_steps()}{section_training()}{section_generation()}{section_results()}
</body></html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/f/"):
            parts = unquote(self.path[3:]).split("/")
            folder = FOLDERS.get(parts[0]) if len(parts) == 2 else None
            path = folder / parts[1] if folder else None
            # Sicurezza: solo immagini che stanno DAVVERO in una delle cartelle previste
            if not path or not path.is_file() or path.suffix not in (".png", ".jpg"):
                self.send_error(404)
                return
            body, ctype = path.read_bytes(), "image/png" if path.suffix == ".png" else "image/jpeg"
        else:
            body, ctype = page().encode(), "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


print(f"Apri http://localhost:{args.port}  (Ctrl+C per fermare)", flush=True)
ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
