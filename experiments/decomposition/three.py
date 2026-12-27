"""Replay the published three-group diagnostic and verify the NN / NQ / QQ scores."""
from hashlib import sha256
from importlib.util import find_spec
import io
import json

import numpy as np

from dapc.decomposition import decompose_three
from dapc.selection import scores
from experiments.calibration.report import write
from .study import REFERENCE


def published_curve():
    """Read approximate fractions from the paper, independently of the QA scores."""
    data = (REFERENCE / "figure1c.csv").read_text(encoding="utf-8")
    if sha256(data.encode()).hexdigest() != "047485771759b033fb7e3221bdbc5ad45b02a129c46888cc0a6baa1084b8db30":
        raise ValueError("Published Figure 1c data changed")
    rows = np.loadtxt(io.StringIO(data), delimiter=",", skiprows=1)
    if (rows.shape != (28, 4) or not np.array_equal(rows[:, 0], np.arange(28))
            or not np.allclose(rows[:, 1:].sum(1), 100, atol=.00002, rtol=0)):
        raise ValueError("Expected percentages for 28 layers")
    return rows[:, 1:]


def profiles(grid, negative):
    """Take the original order's signed scores. Use the full grid only to separate I and S."""
    if grid.shape != (4, 4, 1024) or negative.shape != (1024,):
        raise ValueError("Expected a target, three references, four orders and 1,024 keys")
    if (not np.isfinite(negative).all() or negative.min() < 0 or grid.min() < 0):
        raise ValueError("Expected finite nonnegative attention")
    parts = decompose_three(grid)
    a, neg = grid[0, 0], negative
    f = grid[1:, 0].mean(0, dtype=np.float64)
    b = grid[:, 0].mean(0, dtype=np.float64)
    # Use exactly the selector's FP32 CAD and FP64 reference-mean arithmetic.
    policy = scores(a, {"N": neg, "Q": f})
    result = dict(A=a, L=neg, F=f, B=b, I=parts["I"], S=parts["S"], N=policy["N"], Q=policy["Q"])
    errors = {"A": float(np.max(abs(a - sum(parts.values())))),
              "B": float(np.max(abs(b - (a+3*f)/4))),
              "Q": float(np.max(abs(parts["Q"] - policy["Q"]))),
              "N": float(np.max(abs((a-neg)-policy["N"])))}
    if max(errors.values()) > 1e-9:
        raise ArithmeticError("Inconsistent decomposition or selector scores")
    return result, errors


def report_three(out, manifest, positive, negative, label):
    """The layer percentages are a separate diagnostic and never enter profiles()."""
    if not manifest or len(positive) != len(manifest) or len(negative) != len(manifest):
        raise ValueError("Expected a profile for every selected document")
    dest = out / label
    dest.mkdir(exist_ok=True, parents=True)
    arrays, checks = [], []
    for item, x, neg in zip(manifest, positive, negative, strict=True):
        values, errors = profiles(x, neg)
        arrays.append(values)
        checks.append({**item, **errors})
    write(dest / "identities.csv", checks)
    np.savez_compressed(dest / "components.npz",
                        **{k: np.stack([a[k] for a in arrays]) for k in arrays[0]})
    summary = {"source": label, "blocks": len(manifest), "tokens": len(manifest)*1024,
               "max_error": {key: max(row[key] for row in checks) for key in ("A", "B", "Q", "N")}}
    if label == "three":
        curve = published_curve()
        summary["figure_1c_approx_pct"] = dict(zip("ISQ", curve.mean(0).round(1).tolist()))
        write(dest / "published_layers.csv", [
            {"layer": j, **dict(zip("ISQ", row))} for j, row in enumerate(curve)])
        if find_spec("matplotlib") is not None:
            from .plot_three import draw
            draw(dest, curve)
    text = json.dumps(summary, indent=2)
    (dest / "summary.json").write_text(text + "\n")
    print(text)
    return summary
