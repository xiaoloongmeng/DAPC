"""Score documents and save strictly ordered source selections for a separate reader."""
from __future__ import annotations

import json
from pathlib import Path

from .data import digest, generate, jsonl, write_jsonl

POSITIVE = " Pay more attention to key information about: {question} "
NEGATIVE = " Pay attention to redundant information. "
PRIMARY = ("Vanilla", "Attn", "Attn-QA", "CAD")


def token_span(offsets, interval):
    """Source token indices that overlap [start,end), including a fused leading space."""
    start, end = interval
    hits = [i for i, (a, b) in enumerate(offsets) if a < end and b > start]
    if not hits or offsets[hits[0]][0] > start or offsets[hits[-1]][1] < end:
        raise ValueError("Source span is not covered")
    return hits


def select(scores, budget):
    if not 0 < budget <= len(scores):
        raise ValueError("Invalid source budget")
    return sorted(sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:budget])


def entry_selection(scores, entries, budget):
    """Controlled whole-record diagnostic. No knowledge of which record is queried."""
    ranked = sorted(entries, key=lambda span: max(scores[i] for i in span), reverse=True)
    kept = []
    for span in ranked:
        if len(kept) + len(span) <= budget:
            kept.extend(span)
    if not kept:
        raise ValueError("Budget cannot fit a complete entry. Try more pairs.")
    return sorted(kept)


def legacy_chunks(tokens):
    """Historical Attn loader used a punctuation cut near 1024 tokens."""
    start = 0
    while start < len(tokens):
        last = min(start + 1024, len(tokens) - 1)
        if last < len(tokens) - 1:
            last = next((j for j in range(last, start, -1) if tokens[j] in {".", "\n"}), last)
        yield start, last + 1
        start = last + 1


def attention_scores(attentions):
    # Historical Attn uses the final document row and reserves the first token.
    import torch

    total = sum(layer[0, :, -1].sum(0) for layer in attentions)
    if total.numel() == 1:
        return [1.0]
    tail = (total / sum(layer.shape[1] for layer in attentions))[1:]
    diff = tail.max() - tail.min()
    scaled = (tail - tail.min()) / diff if diff > 1e-8 else torch.zeros_like(tail)
    return [1.0] + scaled.float().tolist()


def profile(model, cache, length, tail):
    """Average the suffix rows, then sum in the layer/head order of the original code."""
    import torch

    ids = torch.tensor([tail], device=model.device)
    try:
        result = model(input_ids=ids, past_key_values=cache, use_cache=True,
                       output_attentions=True, return_dict=True)
        heads = torch.cat([layer[0, :, -len(tail):, :length].mean(dim=1)
                           for layer in result.attentions]).cpu()
        scores = heads[0].clone()
        for head in heads[1:].unbind():
            scores.add_(head)
        if not torch.isfinite(scores).all():
            raise ValueError("Non-finite attention")
        return scores.float()
    finally:
        cache.crop(length)
        if cache.get_seq_length() != length:
            raise RuntimeError("Suffix rows leaked into the next query")


def selections(model, tok, examples, args):
    import torch
    from transformers import DynamicCache

    def encode(text):
        return tok.encode(text, add_special_tokens=False)

    def prefill(ids):
        inp = torch.tensor([ids], device=model.device)
        cache = DynamicCache()
        output = model(input_ids=inp, past_key_values=cache, use_cache=True,
                       output_attentions=True, return_dict=True)
        scores = attention_scores(output.attentions)
        if cache.get_seq_length() != len(ids):
            raise RuntimeError("Scorer must support Transformers DynamicCache")
        return scores, cache

    source = None
    for row in examples:
        if row["context"] != source:
            source = row["context"]
            encoded = tok(source, return_offsets_mapping=True, add_special_tokens=False)
            ids, offsets = encoded.input_ids, encoded.offset_mapping
            n = len(ids)
            if n > 8192:
                raise ValueError("The single-chunk protocol requires <=8192 document tokens")
            budget = int(n * args.rate)
            attn, cache = prefill(ids)
            base = {"Vanilla": list(range(n)), "Attn": select(attn, budget)}
            if args.legacy_attn:
                bounds = list(legacy_chunks(tok.convert_ids_to_tokens(ids)))
                pooled = []
                for start, end in bounds:
                    scores = attn if len(bounds) == 1 else prefill(ids[start:end])[0]
                    kept = select(scores, int((end - start) * args.rate)) if (end-start)*args.rate >= 1 else []
                    pooled.extend(start + i for i in kept)
                base["Attn-1024"] = pooled
            if args.entry:
                entries = [token_span(offsets, pair) for pair in row["entry_spans"]]
                if [i for entry in entries for i in entry] != list(range(n)):
                    raise ValueError("Entry boundaries do not partition the source tokens")
            neg = profile(model, cache, n, encode(NEGATIVE))

        suffix = POSITIVE.format(question=row["input"])
        if ids + encode(suffix) != encode(source + suffix) or ids + encode(NEGATIVE) != encode(source + NEGATIVE):
            raise ValueError("Tokenizer merged across a suffix boundary")
        pos = profile(model, cache, n, encode(suffix))
        cad = (pos - neg).tolist()
        methods = dict(base)
        methods["Attn-QA"] = select(pos.tolist(), budget)
        methods["CAD"] = select(cad, budget)
        if args.entry:
            methods["Entry"] = entry_selection(cad, entries, budget)

        # Only after all token selections are fixed, locate the answer for analysis.
        value = token_span(offsets, row["value_span"])
        for method, keep in methods.items():
            if keep != sorted(set(keep)) or keep[-1] >= n:
                raise ValueError("Invalid token selection")
            parts = bounds if method == "Attn-1024" else [(0, n)]
            text = "\n\n".join(tok.decode([ids[i] for i in keep if lo <= i < hi],
                                           skip_special_tokens=False, clean_up_tokenization_spaces=False)
                               for lo, hi in parts)
            yield dict(id=row["_id"], method=method, source_tokens=n, value_tokens=value,
                       keep=keep, text=text)
        if row["position"] == 0:
            print(f"Scoring document {row['context_id'] + 1}/{args.contexts} ({n} tokens)", flush=True)


def compress(args):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not 0 < args.rate < 1:
        raise ValueError("Choose a retention rate in (0,1)")
    data = generate(args)
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = args.dtype or ("bfloat16" if device.startswith("cuda") else "float32")
    torch.manual_seed(args.seed)
    options = dict(torch_dtype=getattr(torch, dtype), attn_implementation="eager", device_map=device)
    if args.nf4:
        from transformers import BitsAndBytesConfig
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(args.model, **options).model.eval()
    path = args.out / "selections.jsonl"
    with torch.inference_mode():
        write_jsonl(path, selections(model, tok, jsonl(args.out / "examples.jsonl"), args))
    methods = list(PRIMARY)
    if args.legacy_attn:
        methods.append("Attn-1024")
    if args.entry:
        methods.append("Entry")
    meta = dict(model=Path(args.model).name, torch=torch.__version__, transformers=transformers.__version__,
                device=device, dtype=dtype, nf4=args.nf4, methods=methods, rate=args.rate,
                selections_sha256=digest(path), dataset=data)
    (args.out / "compress.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta))
