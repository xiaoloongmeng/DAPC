#!/usr/bin/env bash
# Rebuild Appendix G from the archived measurements and verify all 29 pages.
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${PYTHON:-python3}"
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
"$python_bin" -m experiments.calibration.report --reference --out "$tmp"
cp paper/calibration.tex "$tmp"
(cd "$tmp" && pdflatex -halt-on-error -interaction=nonstopmode calibration.tex)
"$python_bin" - "$tmp" <<'PY'
import shutil
import sys
from pathlib import Path

import pymupdf

tmp = Path(sys.argv[1])
source = Path("paper/DAPC-extended.pdf")
rebuilt = tmp / source.name
with pymupdf.open(source) as book, pymupdf.open(tmp / "calibration.pdf") as page:
    if len(book) != 29 or len(page) != 1 or book[-1].rect != page[0].rect:
        raise ValueError("Expected the 29-page extended paper and a one-page Appendix G")
    book.delete_page(28)
    book.insert_pdf(page)
    book.save(rebuilt, garbage=1, deflate=True)

with pymupdf.open(source) as original, pymupdf.open(rebuilt) as output:
    for i, (a, b) in enumerate(zip(original, output, strict=True), 1):
        if (a.rect != b.rect or a.get_text() != b.get_text() or
                a.get_pixmap(dpi=144).digest != b.get_pixmap(dpi=144).digest):
            raise ValueError(f"Page {i} differs from the released paper")
out = Path("runs/paper") / source.name
out.parent.mkdir(exist_ok=True, parents=True)
shutil.copyfile(rebuilt, out)
print(f"Rebuilt Appendix G and verified all 29 pages at 144 dpi. Saved {out}")
PY
