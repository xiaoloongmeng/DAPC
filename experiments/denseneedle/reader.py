"""Offline generation. Only the selected text and question enter the prompt."""
from __future__ import annotations

import json
from pathlib import Path

from .data import digest, jsonl, write_jsonl

PROMPT = ("Read the following entries and answer the question. Only give me the exact value "
          "and do not output any other words.\n\n{context}\n\n{input}\nThe value is:")


def prompts(out, tokenizer):
    info = json.loads((out / "compress.json").read_text())
    src = out / "examples.jsonl"
    selected = out / "selections.jsonl"
    if digest(src) != info["dataset"]["examples_sha256"] or digest(selected) != info["selections_sha256"]:
        raise ValueError("Dataset or selections changed after scoring")
    questions = {row["_id"]: row["input"] for row in jsonl(src)}
    seen = set()
    for row in jsonl(selected):
        key = (row["id"], row["method"])
        if key in seen or row["method"] not in info["methods"]:
            raise ValueError(f"Duplicate or unexpected selection {key}")
        seen.add(key)
        text = PROMPT.format(context=row["text"], input=questions[row["id"]])
        tokens = tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                               tokenize=True, add_generation_prompt=True)
        yield key, tokens
    if len(seen) != len(questions) * len(info["methods"]):
        raise ValueError("Missing selections")


def backend(args, tok, dtype):
    import torch

    sampling = dict(top_p=0.8, top_k=20, repetition_penalty=1.05, temperature=args.temperature)
    if args.engine == "vllm":
        import vllm

        cap = 4096
        engine = vllm.LLM(
            model=args.model, dtype=dtype, seed=args.seed, gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=cap, max_num_seqs=args.batch_size, enforce_eager=True,
        )
        sample = vllm.SamplingParams(**sampling, max_tokens=args.max_tokens, seed=args.seed)

        def run(ids):
            if any(len(x) + args.max_tokens > cap for x in ids):
                raise ValueError("Prompt and requested output exceed the reader window")
            outputs = engine.generate([dict(prompt_token_ids=x) for x in ids], sample, use_tqdm=False)
            if [x.prompt_token_ids for x in outputs] != ids:
                raise ValueError("Reader input changed")
            return [x.outputs[0].text for x in outputs]

        return run, vllm.__version__

    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=getattr(torch, dtype),
                                                 device_map=args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.eval()
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    @torch.inference_mode()
    def run(ids):
        inputs = tok.pad({"input_ids": ids}, padding=True, return_tensors="pt").to(model.device)
        options = sampling if args.temperature > 0 else dict(repetition_penalty=1.05)
        out = model.generate(**inputs, max_new_tokens=args.max_tokens, do_sample=args.temperature > 0,
                             pad_token_id=tok.pad_token_id, **options)
        return tok.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)

    return run, None


def read(args):
    import torch
    import transformers

    if args.temperature < 0:
        raise ValueError("Temperature must be nonnegative")
    torch.manual_seed(args.seed)
    dtype = args.dtype or ("bfloat16" if (args.device or "cuda").startswith("cuda")
                           and torch.cuda.is_available() else "float32")
    tok = transformers.AutoTokenizer.from_pretrained(args.model)
    requests = list(prompts(args.out, tok))
    run, version = backend(args, tok, dtype)

    def predictions():
        for i in range(0, len(requests), args.batch_size):
            batch = requests[i:i + args.batch_size]
            responses = run([ids for _, ids in batch])
            for ((uid, method), ids), answer in zip(batch, responses, strict=True):
                yield dict(id=uid, method=method, prompt_length=len(ids), prediction=answer.strip())
            if i % (args.batch_size * 10) == 0:
                print(f"Read {i+len(batch)}/{len(requests)}", flush=True)

    path = args.out / "predictions.jsonl"
    write_jsonl(path, predictions())
    meta = dict(engine=args.engine, vllm=version, model=Path(args.model).name, dtype=dtype, torch=torch.__version__,
                transformers=transformers.__version__, seed=args.seed, temperature=args.temperature,
                top_k=20, top_p=0.8, repetition_penalty=1.05, max_tokens=args.max_tokens, batch_size=args.batch_size,
                requests=len(requests), selections_sha256=digest(args.out / "selections.jsonl"),
                predictions_sha256=digest(path))
    (args.out / "reader.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta))
