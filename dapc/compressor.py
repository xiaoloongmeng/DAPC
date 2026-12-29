"""Qwen2.5 compression with the same suffix scoring and span selector as the QA study."""
from dataclasses import dataclass

from .selection import METHODS, scores, select_method

POS = " Pay more attention to key information about: "
NEG = " Pay attention to redundant information. "
REFS = {"queries": [
    "What dates and time periods are mentioned?",
    "Which people and organizations are named?",
    "What locations and places are described?",
]}


def suffix(tok, template, q):
    text = POS + template.format(input=q) + " "
    return tok.encode(text, add_special_tokens=False)


def plan(arm):
    bound, rank = METHODS[arm]
    keys = ["N"] if "N" in (bound, rank) else []
    if rank in ("Q", "P1", "NA"):
        keys.append(rank)
    return keys


def make_refs(tok, template, keys, refs=REFS):
    result = {}
    for key in keys:
        if key == "N":
            result[key] = [tok.encode(NEG, add_special_tokens=False)]
        else:
            values = {"Q": refs["queries"], "P1": refs["queries"][:1], "NA": ["N/A"]}[key]
            result[key] = [suffix(tok, template, text) for text in values]
    return result


def decode(tok, ids, ix):
    return tok.decode([ids[i] for i in ix], skip_special_tokens=False,
                      clean_up_tokenization_spaces=False)


def groups(ids, chunk_size=1024):
    """Batch up to eight equally sized chunks, leaving the short tail unpadded."""
    if chunk_size < 1:
        raise ValueError("Expected a positive chunk size")
    end = len(ids) // chunk_size * chunk_size
    batch = 8 * chunk_size
    for start in range(0, end, batch):
        yield [ids[j:j + chunk_size] for j in range(start, min(start + batch, end), chunk_size)]
    if end < len(ids):
        yield [ids[end:]]


def profile(model, kv, b, n, query):
    """Read a suffix against b cached chunks of n tokens and restore their KV.

    The layer/head sum and suffix-row mean are taken in FP32. The result is
    a flat NumPy array in source order. Call inside torch.inference_mode().
    """
    import torch

    if kv.get_seq_length() != n:
        raise ValueError("The cache must contain exactly the source tokens")
    ids = torch.tensor([query] * b, device=model.device)
    mask = torch.ones((b, n + len(query)), device=model.device, dtype=torch.long)
    try:
        out = model(input_ids=ids, attention_mask=mask, past_key_values=kv,
                    use_cache=True, output_attentions=True, num_logits_to_keep=1,
                    return_dict=True)
        if not out.attentions or out.attentions[0] is None:
            raise RuntimeError("Expected attention weights from Qwen2 SDPA with eager readout")
        score = torch.zeros((b, n), device=model.device, dtype=torch.float32)
        for att in out.attentions:
            score.add_(att[:, :, :, :n].float().mean(dim=2).sum(dim=1))
    finally:
        kv.crop(n)
    if kv.get_seq_length() != n:
        raise RuntimeError("A suffix changed the length of the source cache")
    return score.cpu().numpy().ravel()


def score_document(model, ids, queries, chunk_size=1024):
    """Score one set of equally sized chunks at a time, reusing each source prefill."""
    import numpy as np
    import torch
    from transformers import DynamicCache

    if not len(queries) or not len(ids):
        raise ValueError("Expected nonempty source and query list")
    x = np.empty((len(queries), len(ids)), dtype=np.float32)
    start = 0
    with torch.inference_mode():
        for blocks in groups(ids, chunk_size):
            b, n = len(blocks), len(blocks[0])
            src = torch.tensor(blocks, device=model.device)
            cache = model(input_ids=src, past_key_values=DynamicCache(), use_cache=True,
                          num_logits_to_keep=1, output_attentions=False,
                          return_dict=True).past_key_values
            for j, query in enumerate(queries):
                x[j, start:start+b*n] = profile(model, cache, b, n, query)
            start += b * n
            del cache
    if start != len(ids) or not np.isfinite(x).all() or x.min() < 0:
        raise ValueError("Incomplete or non-finite attention")
    return x


@dataclass(frozen=True)
class DAPCConfig:
    """Use a source-token budget or give keep_ratio to override it."""

    chunk_size: int = 1024
    target_len: int | None = 2000
    keep_ratio: float | None = None
    method: str = "NN"
    template: str = "{input}"

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f"Unknown method: {self.method}")
        sizes = (self.chunk_size,) if self.target_len is None else (self.chunk_size, self.target_len)
        if any(type(n) is not int or n < 1 for n in sizes):
            raise ValueError("Chunk size and budget must be positive integers")
        if self.keep_ratio is not None and not 0 < self.keep_ratio <= 1:
            raise ValueError("Expected a ratio in (0, 1]")
        if "{input}" not in self.template:
            raise ValueError("Provide a template with a {input} question field")


class DAPCCompressor:
    """Compress a document with Qwen2.5. Attention uses a shared prefill per chunk."""

    def __init__(self, model_name, config=None, device_map=None, torch_dtype=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.cfg = config or DAPCConfig()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if device_map is None:
            device_map = "cuda:0" if torch.cuda.is_available() else "cpu"
        if torch_dtype is None:
            torch_dtype = torch.float32 if str(device_map) == "cpu" else torch.bfloat16
        elif isinstance(torch_dtype, str) and torch_dtype != "auto":
            torch_dtype = getattr(torch, torch_dtype)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch_dtype, device_map=device_map,
            attn_implementation="sdpa").eval()

    def compress(self, context: str, question: str):
        """Keep source positions in document order. Only the context counts toward the budget."""
        import numpy as np

        cfg, tok = self.cfg, self.tokenizer
        ids = tok.encode(context, add_special_tokens=False)
        if not ids or not context.strip() or not question.strip():
            raise ValueError("Provide a document and a question")
        if cfg.keep_ratio is not None:
            k = max(1, int(len(ids) * cfg.keep_ratio))
        else:
            k = min(len(ids), cfg.target_len or len(ids))

        if k == len(ids):
            ix = list(range(k))
        else:
            refs = make_refs(tok, cfg.template, plan(cfg.method))
            prompts = [q for group in refs.values() for q in group]
            prompts.append(suffix(tok, cfg.template, question))
            x = score_document(self.model, ids, prompts, cfg.chunk_size)
            backgrounds = {}
            start = 0
            for key, group in refs.items():
                stop = start + len(group)
                backgrounds[key] = x[start:stop].mean(0, dtype=np.float64) if key == "Q" else x[start]
                start = stop
            values = scores(x[-1], backgrounds)
            ix = select_method(values, cfg.method, k, chunk_size=cfg.chunk_size)

        return {"compressed_prompt": decode(tok, ids, ix), "selected_positions": ix,
                "original_len": len(ids), "kept_tokens": len(ix), "actual_ratio": len(ix) / len(ids)}
