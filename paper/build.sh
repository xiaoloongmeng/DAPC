#!/usr/bin/env bash
# Rebuild the new page from archived statistics. Append it as an incremental PDF update.
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${PYTHON:-python3}"
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
"$python_bin" -m experiments.calibration.report --reference --out "$tmp"
cp paper/calibration.tex "$tmp"
(cd "$tmp" && pdflatex -halt-on-error -interaction=nonstopmode calibration.tex)
"$python_bin" - "$tmp" <<'PY'
import hashlib
import shutil
import sys
from pathlib import Path

import pymupdf

tmp = Path(sys.argv[1])
source = Path("paper/DAPC-complete.pdf")
original = source.read_bytes()
if hashlib.sha256(original).hexdigest() != "01020344fbffd444c04e00c76931a8aa5fd70ee12d32f3af8f4bb914de810123":
    raise ValueError("Unexpected camera-ready PDF")
extended = tmp / "extended.pdf"
extended.write_bytes(original)
with pymupdf.open(extended) as dst, pymupdf.open(tmp / "calibration.pdf") as page:
    if len(dst) != 28 or len(page) != 1 or dst[-1].rect != page[0].rect:
        raise ValueError("Check page count and page size before appending")
    dst.insert_pdf(page)
    dst.saveIncr()
if not extended.read_bytes().startswith(original):
    raise ValueError("Original PDF prefix changed")
with pymupdf.open(source) as a, pymupdf.open(extended) as b:
    for i in range(len(a)):
        if (a[i].get_text() != b[i].get_text() or
                a[i].get_pixmap(dpi=144).digest != b[i].get_pixmap(dpi=144).digest):
            raise ValueError(f"Changed original page {i+1}")
    print(f"{len(a)} original pages verified at 144 dpi, {len(b)} pages total")
out = Path("runs/paper")
out.mkdir(exist_ok=True, parents=True)
shutil.copyfile(tmp / "calibration.pdf", out / "DAPC-appendix-G.pdf")
shutil.copyfile(extended, out / "DAPC-extended.pdf")
PY
