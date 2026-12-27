"""CLI for DenseNeedle. Separate scorer and reader commands permit separate environments."""
import argparse
from pathlib import Path

DEFAULT = "Qwen/Qwen2.5-7B-Instruct"


def positive(text):
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    for stage in ("generate", "compress", "read", "report", "archive"):
        p = sub.add_parser(stage)
        p.add_argument("--out", type=Path, required=True)
        if stage in {"generate", "compress"}:
            p.add_argument("--contexts", type=positive, default=50)
            p.add_argument("--pairs", type=positive, default=50)
            p.add_argument("--seed", type=int, default=42)
            p.add_argument("--design", choices=["sweep", "relocate"], default="sweep")
        if stage in {"compress", "read"}:
            p.add_argument("--model", default=DEFAULT)
            p.add_argument("--device", help="Torch device, default CUDA when available")
            p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"])
        if stage == "compress":
            p.add_argument("--rate", type=float, default=0.3)
            p.add_argument("--entry", action="store_true", help="Also run the controlled whole-entry comparison")
            p.add_argument("--legacy-attn", action="store_true", help="Also run historical chunked Attn")
            p.add_argument("--nf4", action="store_true", help="Use bitsandbytes 4-bit weights on CUDA")
        if stage == "read":
            p.add_argument("--engine", choices=["hf", "vllm"], default="hf")
            p.add_argument("--seed", type=int, default=42)
            p.add_argument("--batch-size", type=positive, default=8)
            p.add_argument("--temperature", type=float, default=0.5)
            p.add_argument("--max-tokens", type=positive, default=128)
            p.add_argument("--gpu-memory-utilization", type=float, default=0.8)
        if stage in {"report", "archive"}:
            p.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    if args.stage == "generate":
        from .data import generate
        generate(args)
    elif args.stage == "compress":
        from .compress import compress
        compress(args)
    elif args.stage == "read":
        from .reader import read
        read(args)
    else:
        from .report import report
        report(args.out, args.stage == "archive", plot=not args.no_plot)


if __name__ == "__main__":
    main()
