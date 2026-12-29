"""Recover the 28 plotted triplets from Figure 1c of the released vector PDF."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path


def extract(pdf):
    import pymupdf

    if sha256(pdf.read_bytes()).hexdigest() != "a3bd1149a1520197faeb57d9bfca51c7be4265fcac0a99eae5356add121d240e":
        raise ValueError("Expected the archived DAPC-extended.pdf")
    # Matplotlib's stackplot traces each band's lower edge left to right,
    # then the upper edge in reverse. PDF y coordinates increase downwards.
    colors = {(8, 81, 156): "S", (107, 174, 214): "I", (192, 80, 77): "Q"}
    widths = {}
    with pymupdf.open(pdf) as doc:
        for path in doc[2].get_drawings():
            items = path["items"]
            if not path["fill"] or len(items) != 56:
                continue
            name = colors[tuple(round(c*255) for c in path["fill"])]
            lower = [item[2] for item in items[:28]]
            upper = [item[2] for item in reversed(items[28:])]
            if name in widths or any(abs(a.x-b.x) > 1e-3 or a.y <= b.y for a, b in zip(lower, upper)):
                raise ValueError("Unexpected layer geometry")
            widths[name] = [a.y-b.y for a, b in zip(lower, upper)]
    if set(widths) != set("ISQ"):
        raise ValueError("Expected three bands")
    for layer in range(28):
        total = sum(w[layer] for w in widths.values())
        yield [layer, *(f"{100*widths[k][layer]/total:.5f}" for k in "ISQ")]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=Path("paper/DAPC-extended.pdf"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        table = csv.writer(f, lineterminator="\n")
        table.writerow(["layer", "I", "S", "Q"])
        table.writerows(extract(args.pdf))
