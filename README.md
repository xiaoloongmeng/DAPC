# DAPC

A lightweight implementation of Debiased Attention-based Prompt Compression (DAPC) for long-context inference. This demo includes contrast-based attention scoring, LongBench compression and evaluation, and an MQAR diagnostic.

The complete camera-ready paper, including supplementary material, is available [here](paper/DAPC-complete.pdf).

## Installation

Python 3.10 or later is required.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick start

Run the MQAR diagnostic and a small LongBench compression example with a Hugging Face model or a local model path:

```bash
bash scripts/reproduce_smoke.sh Qwen/Qwen2.5-0.5B-Instruct
```

The script writes its results to `runs/`. It downloads or loads the model and LongBench data as needed. To run compression, vLLM inference, and evaluation together:

```bash
START_VLLM=1 COMPRESS_MODEL=Qwen/Qwen2.5-0.5B-Instruct \
  bash scripts/reproduce_full.sh
```

See the scripts for configurable model, dataset, and output settings. This repository is a lightweight demo, not the full experimental codebase.
