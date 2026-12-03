"""Griglia di confronto: le stesse foglie MALATE (stessi seed) da più cartelle sintetiche,
più una riga di foto VERE di allenamento. Serve a giudicare a occhio la gravità dei sintomi.

Uso:
    python scripts/make_comparison_grid.py --dirs pilot_r16 neutral_r16 --out docs/module6/confronto_neutra.jpg
"""

import argparse
import csv
import random

from PIL import Image, ImageDraw, ImageOps

from plant_lora.config import PATHS

parser = argparse.ArgumentParser()
parser.add_argument("--dirs", nargs="+", required=True, help="cartelle in data/synthetic/")
parser.add_argument("--out", required=True)
parser.add_argument("--n", type=int, default=8)
parser.add_argument("--label", default="downy_mildew")
args = parser.parse_args()

W, LEFT = 160, 110
rows = len(args.dirs) + 1
grid = Image.new("RGB", (LEFT + W * args.n, W * rows), "white")
draw = ImageDraw.Draw(grid)

for r, name in enumerate(args.dirs):
    draw.text((5, r * W + W // 2), name, fill="black")
    for i in range(args.n):
        img = Image.open(PATHS.root / "data" / "synthetic" / name / f"{args.label}_s{10000 + i}.png")
        grid.paste(img.convert("RGB").resize((W, W)), (LEFT + i * W, r * W))

with open(PATHS.root / "data" / "splits" / "manifest.csv") as f:
    real = [x for x in csv.DictReader(f) if x["source"] == "zenodo_portugal"
            and x["split"] == "train" and x["label"] == args.label]
random.seed(7)
draw.text((5, (rows - 1) * W + W // 2), "VERE", fill="black")
for i, x in enumerate(random.sample(real, args.n)):
    img = ImageOps.fit(ImageOps.exif_transpose(Image.open(PATHS.root / x["file"])).convert("RGB"), (W, W))
    grid.paste(img, (LEFT + i * W, (rows - 1) * W))

grid.save(PATHS.root / args.out, quality=90)
print(f"Salvata {args.out}")
