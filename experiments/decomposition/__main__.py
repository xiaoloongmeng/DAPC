"""Rebuild Figure 1c and verify the three components. Use reference for the earlier four-way study."""
import argparse
from pathlib import Path

from experiments.calibration.protocol import MODEL
from .study import blocks, reference, report
from .layers import archived_curve, emit, layer_blocks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", default="three",
                        choices=("three", "score-three", "reference", "check-inputs", "score", "score-layers",
                                 "score-pairs", "score-prefix", "paper-report"))
    parser.add_argument("--work", type=Path, default=Path("runs/calibration"))
    parser.add_argument("--out", type=Path, default=Path("runs/decomposition"))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--limit", type=int, help="First N documents for an engineering check")
    args = parser.parse_args()
    manifest = blocks()
    if args.limit is not None:
        if not 1 <= args.limit <= len(manifest):
            parser.error("--limit is outside the fixed cohort")
        manifest = manifest[:args.limit]
    if args.mode in ("score-pairs", "score-prefix", "paper-report"):
        if args.mode == "paper-report" and args.limit is not None:
            parser.error("The paper report requires all 300 samples")
        from .comparison import fresh
        fresh(args)
        return
    if args.mode == "score-layers":
        from .measure_layers import score_layers
        selected = layer_blocks()[:len(manifest)]
        label = "score-layers" if len(selected) == 261 else f"score-layers-first-{len(selected)}"
        emit(args.out / label, score_layers(args, selected))
        return
    if args.mode in ("three", "reference"):
        x, neg = reference()
        arrays = x[:len(manifest)], neg[:len(manifest)]
    else:
        from .collect import run
        arrays = run(args, manifest)
        if args.mode == "check-inputs":
            return
    label = args.mode if len(manifest) == 261 else f"{args.mode}-first-{len(manifest)}"
    if args.mode in ("three", "score-three"):
        from .three import report_three
        report_three(args.out, manifest, *arrays, label)
        return
    report(args.out, manifest, *arrays, label)
    if label == "reference":
        from .comparison import replay
        curve = archived_curve()
        emit(args.out / label, curve)
        replay(args.out / label, curve)


if __name__ == "__main__":
    main()
