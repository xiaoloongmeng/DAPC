"""Time one compression request at a time, with or without a cached document.

The quality scorer also uses groups() and profile(). Loading a model, sampling a
GPU, and writing output only happen from the command-line entry point.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import time
import uuid
from collections import defaultdict
from pathlib import Path

SEED = 20261224
MODES = ("first", "kv", "bg", "fresh")
STAGES = ("encode", "suffix", "source", "background", "positive", "combine", "other")


def groups(ids):
    """Yield up to eight equal-length 1,024-token chunks. Never pad a short tail."""
    end = len(ids) // 1024 * 1024
    for i in range(0, end, 8192):
        yield [ids[j:j + 1024] for j in range(i, min(i + 8192, end), 1024)]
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


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _save(path, obj):
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    partial.replace(path)


def _sample(records):
    """Use within-task length quartiles for pairs and medians for singletons."""
    tasks = defaultdict(list)
    for record in records:
        questions = {}
        for q in record["qs"]:
            questions.setdefault(" ".join(q["input"].casefold().split()), q)
        _require(questions, "A source has no question")
        tasks[record["dataset"]].append({**record, "qs": list(questions.values())[:2]})
    _require(tasks, "No source documents in docs.jsonl")
    selected = []
    for _, docs in sorted(tasks.items()):
        pairs = [d for d in docs if len(d["qs"]) == 2]
        pool = sorted(pairs or docs, key=lambda d: (len(d["ids"]), d["doc"]))
        fractions = (0.25, 0.75) if pairs else (0.5,)
        for i in sorted({int(q * len(pool)) for q in fractions}):
            selected.append(pool[i])
    return selected


def _documents(path, tok):
    from .protocol import digest, suffix

    with path.open(encoding="utf-8") as f:
        docs = _sample(json.loads(line) for line in f if line.strip())
    for d in docs:
        d["text"] = tok.decode(d["ids"], skip_special_tokens=False,
                               clean_up_tokenization_spaces=False)
        _require(_sha(d["text"].encode()) == d["doc"], "Source text digest mismatch")
        _require(tok.encode(d["text"], add_special_tokens=False) == d["ids"],
                 "Source does not round-trip through this tokenizer")
        _require(d["eligible"] == len(d["ids"]) // 16 * 16, "Incorrect eligible prefix")
        for q in d["qs"]:
            _require(digest(suffix(tok, d["dataset"], q["input"])) == q["sha"],
                     f"Query token digest mismatch for {q['sid']}")
        _require(len({q["sha"] for q in d["qs"]}) == len(d["qs"]),
                 "Distinct questions produced identical query tokens")
    return docs


def _schedule(n, arms, repeats, seed):
    rng = random.Random(seed)
    jobs = [(i, arm) for i in range(n) for arm in arms]
    schedule = []
    for r in range(repeats):
        rng.shuffle(jobs)
        schedule.extend([r, i, arm] for i, arm in jobs)
    return schedule


def _kv_bytes(caches):
    # A cropped tensor can still retain the storage of the whole suffix.
    storage = {}
    for cache in caches:
        for tensor in cache.key_cache + cache.value_cache:
            block = tensor.untyped_storage()
            storage[block.data_ptr()] = block.nbytes()
    return sum(storage.values())


class _Session:
    """No scores or selections computed for an actual question persist in the cache."""

    def __init__(self, model, tokenizer, doc, arm):
        self.model, self.tok, self.doc, self.arm = model, tokenizer, doc, arm
        self.kv, self.bg, self.ids = [], {}, None
        self.cuda = model.device.type == "cuda"

    def _stamp(self):
        if self.cuda:
            import torch
            torch.cuda.synchronize(self.model.device)
        return time.perf_counter()

    def ask(self, mode, order):
        import numpy as np
        import torch
        from transformers import DynamicCache
        from .protocol import choose, digest, make_refs, plan, scores, suffix

        cold = mode in ("first", "fresh")
        keep = mode == "first"
        reuse = mode == "kv"
        doc = self.doc
        q = doc["qs"][0 if keep else 1]
        if self.cuda:
            torch.cuda.reset_peak_memory_stats(self.model.device)
        base = torch.cuda.memory_allocated(self.model.device) if self.cuda else 0
        ts = dict.fromkeys(STAGES, 0.0)
        start = self._stamp()
        ids = self.ids if reuse else self.tok.encode(doc["text"], add_special_tokens=False)
        if keep:
            self.ids = ids
        mark = self._stamp()
        ts["encode"] = mark - start
        pos = suffix(self.tok, doc["dataset"], q["input"])
        refs = make_refs(self.tok, doc["dataset"], plan(self.arm)) if cold else {}
        ts["suffix"] = self._stamp() - mark

        active, profiles = [], defaultdict(list)
        for i, block in enumerate(groups(ids)):
            b, n = len(block), len(block[0])
            if reuse:
                cache = self.kv[i]
            else:
                mark = self._stamp()
                x = torch.tensor(block, device=self.model.device)
                cache = self.model(input_ids=x, past_key_values=DynamicCache(),
                                   use_cache=True, output_attentions=False,
                                   num_logits_to_keep=1, return_dict=True).past_key_values
                del x
                if keep:
                    self.kv.append(cache)
                ts["source"] += self._stamp() - mark
            if refs:
                mark = self._stamp()
                for key, seq in refs.items():
                    values = [profile(self.model, cache, b, n, u) for u in seq]
                    profiles[key].append(np.mean(values, axis=0, dtype="float64")
                                         if key == "Q" else values[0])
                    del values
                ts["background"] += self._stamp() - mark
            mark = self._stamp()
            active.append(profile(self.model, cache, b, n, pos))
            ts["positive"] += self._stamp() - mark
            del cache
        mark = self._stamp()
        a = np.concatenate(active)
        bg = {k: np.concatenate(v) for k, v in profiles.items()} if cold else self.bg
        if keep:
            self.bg = bg
        paired = scores(a, bg)
        stop = self._stamp()
        ts["combine"] = stop - mark
        common = stop - start
        ts["other"] = common - sum(ts.values())

        # Each budget pays for its own span construction, selection and decoding.
        outputs = {}
        for budget in order:
            mark = self._stamp()
            ix, text = choose(self.tok, ids, doc["eligible"], paired, q["sid"], self.arm, budget)
            dt = self._stamp() - mark
            outputs[budget] = dict(select=dt, total=dt + common, selected=len(ix),
                                   selection=digest(ix), text=_sha(text.encode()))
        _require(ids == doc["ids"] and digest(pos) == q["sha"], "Source or query changed")
        _require(len(a) == len(ids) and set(bg) == set(plan(self.arm)), "Wrong profile")
        _require(all(np.isfinite(v).all() for v in paired.values()), "Nonfinite scores")
        peak = torch.cuda.max_memory_allocated(self.model.device) if self.cuda else 0
        return dict(mode=mode, sid=q["sid"], times=ts, common=common, budgets=outputs,
                    positive_tokens=len(pos), extra_tokens=sum(len(u) for v in refs.values() for u in v),
                    kv_bytes=_kv_bytes(self.kv), background_bytes=sum(v.nbytes for v in self.bg.values()),
                    base_alloc=base, peak_alloc=peak, order=list(order),
                    score_sha={k: _sha(v.tobytes()) for k, v in paired.items()})


def _identity(r):
    return (r["sid"], r["score_sha"],
            {b: (y["selection"], y["text"], y["selected"]) for b, y in r["budgets"].items()})


def _trajectory(model, tok, d, arm, order):
    session = _Session(model, tok, d, arm)
    rows = [session.ask("first", order)]
    if len(d["qs"]) == 2:
        rows.append(session.ask("kv", order))
        session.kv.clear()
        session.ids = None
        rows.append(session.ask("bg", order))
        session.bg.clear()
        rows.append(session.ask("fresh", order))
        _require(rows[1]["sid"] != rows[0]["sid"], "Expected a different second question")
        _require(_identity(rows[1]) == _identity(rows[2]) == _identity(rows[3]),
                 f"Cache changed the scores or selection for {d['doc']} / {arm}")
    return rows


def _device_uuid(device):
    """Resolve the chosen logical device even when CUDA_VISIBLE_DEVICES remaps it."""
    import torch
    raw = str(torch.cuda.get_device_properties(device).uuid)
    return "GPU-" + str(uuid.UUID(raw.removeprefix("GPU-")))


def _smi(gpu, query):
    return ["nvidia-smi", "-i", gpu, query, "--format=csv,noheader,nounits"]


def _foreign(gpu):
    text = subprocess.check_output(_smi(gpu, "--query-compute-apps=pid"), text=True)
    return sorted({s.strip() for s in text.splitlines() if s.strip()} - {str(os.getpid())})


def _run(out, args, tok, docs, arms, device, gpu):
    import torch
    import transformers
    from dapc import selection
    from . import protocol

    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map=str(device),
    ).eval()
    _require(model.config._attn_implementation == "sdpa", "Expected SDPA prefill")
    schedule = _schedule(len(docs), arms, args.repeats, SEED)
    items = [dict(doc=d["doc"], task=d["dataset"], n=len(d["ids"]), eligible=d["eligible"],
                  sids=[q["sid"] for q in d["qs"]]) for d in docs]
    paths = [args.work / "docs.jsonl", Path(__file__), Path(selection.__file__), Path(protocol.__file__),
             Path(protocol.__file__).with_name("templates.json")]
    spec = dict(docs=items, seed=SEED, schedule=schedule, arms=arms, repeats=args.repeats,
                gpu=torch.cuda.get_device_name(device), torch=str(torch.__version__),
                transformers=transformers.__version__, model=args.model,
                revision=getattr(model.config, "_commit_hash", None),
                model_config=_sha(model.config.to_json_string().encode()),
                sha={p.name: _sha(p.read_bytes()) for p in paths},
                device=subprocess.check_output(_smi(gpu, "--query-gpu=uuid,driver_version"),
                                               text=True).strip(),
                prefill="sdpa", suffix="output_attentions=True, explicit all-ones mask")
    path = out / "spec.json"
    if path.exists():
        _require(json.loads(path.read_text()) == spec, "Existing timing run has a different spec")
    else:
        _require(not any(out.glob("row_*.json")), "Found orphan timing rows without a spec")
        _save(path, spec)
    if all((out / f"row_{t:04d}.json").is_file() for t in range(len(schedule))):
        return

    fields = "--query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw"
    with (out / "gpu.csv").open("a") as log:
        proc = subprocess.Popen(_smi(gpu, fields) + ["-l", "2"], stdout=log)
        try:
            _measure(out, model, tok, docs, arms, device, gpu, schedule)
            _require(proc.poll() is None, "nvidia-smi sampling stopped unexpectedly")
        finally:
            proc.terminate()
            proc.wait()


def _measure(out, model, tok, docs, arms, device, gpu, schedule):
    import torch
    from .protocol import BUDGETS

    warm = next((d for d in docs if d["dataset"] == "narrativeqa"), docs[0])
    _trajectory(model, tok, warm, "NQ", BUDGETS)
    torch.cuda.synchronize(device)
    for t, (r, i, arm) in enumerate(schedule):
        target = out / f"row_{t:04d}.json"
        if target.exists():
            _require(json.loads(target.read_text())["key"] == [r, i, arm], f"Wrong key in {target}")
            continue
        before = _foreign(gpu)
        if before:
            raise RuntimeError(f"GPU busy with {before}. Resume when free.")
        order = BUDGETS
        if (r + i + arms.index(arm)) % 2:
            order = order[::-1]
        start = time.time()
        rows = _trajectory(model, tok, docs[i], arm, order)
        end = time.time()
        after = _foreign(gpu)
        record = dict(key=[r, i, arm], rows=rows, start=start, end=end, before=before, after=after)
        if after:
            _save(out / f"excluded_{t:04d}_{time.time_ns()}.json", record)
            raise RuntimeError(f"GPU busy with {after}. Trajectory excluded. Resume when free.")
        _save(target, record)
        print(f"{t + 1}/{len(schedule)} {arm} {docs[i]['dataset']} {end - start:.2f}s", flush=True)


def _quality(work, tok, docs, arms):
    """Post-run check against separately scored vectors and optional QA prompts."""
    import numpy as np
    from .protocol import BUDGETS, choose, digest, plan, scores

    expected = {}
    for d in docs:
        with np.load(work / "vectors" / f"{d['doc']}.npz") as z:
            x = z["x"]
            sids = z["sids"].tolist()
            _require(str(z["doc"]) == d["doc"], "Unexpected QA source")
        path = work / "prompts" / f"{d['doc']}.jsonl"
        qa = {}
        if path.exists():
            with path.open(encoding="utf-8") as f:
                for r in map(json.loads, f):
                    qa[r["sid"], r["arm"], r["budget"]] = r["selection"]
        backgrounds = dict(N=x[0], P1=x[1], Q=x[1:4].mean(0, dtype="float64"), NA=x[4])
        for q in d["qs"]:
            sid = q["sid"]
            a = x[5 + sids.index(sid)]
            for arm in arms:
                v = scores(a, {k: backgrounds[k] for k in plan(arm)})
                hashes = {k: _sha(y.tobytes()) for k, y in v.items()}
                for budget in BUDGETS:
                    key = sid, arm, budget
                    ix, text = choose(tok, d["ids"], d["eligible"], v, sid, arm, budget)
                    chosen = digest(ix)
                    if key in qa:
                        _require(qa[key] == chosen, f"QA prompt selection changed for {key}")
                    expected[key] = (chosen, _sha(text.encode()), hashes)
    return expected


def _measurements(r, d, arm, budgets):
    """Validate stage accounting, cache use, budget sizes and signatures."""
    from .protocol import budget_size, plan

    sid, mode, ts = r["sid"], r["mode"], r["times"]
    _require(sid == d["sids"][int(mode != "first")], "Unexpected question")
    _require(set(ts) == set(STAGES) and all(math.isfinite(t) and t >= 0 for t in ts.values()),
             f"Invalid time for {sid}")
    _require(abs(sum(ts.values()) - r["common"]) < 1e-8, "Stage totals disagree")
    _require((ts["source"] > 0) == (mode != "kv") and ts["positive"] > 0, "Missing forward")
    _require((r["kv_bytes"] > 0) == (mode in ("first", "kv")), "Wrong KV state")
    keys = plan(arm)
    need_bg = bool(keys) and mode in ("first", "fresh")
    _require((ts["background"] > 0) == need_bg == (r["extra_tokens"] > 0), "Wrong references")
    held = d["n"] * sum(8 if k == "Q" else 4 for k in keys)
    _require(r["background_bytes"] == (0 if mode == "fresh" else held), "Wrong background size")
    _require(set(r["score_sha"]) == {"A", *keys}, "Unexpected scores")
    _require(set(r["budgets"]) == set(budgets), "Budget mismatch")
    for b in budgets:
        y = r["budgets"][b]
        _require(y["selected"] == budget_size(d["n"], b), "Wrong number selected")
        _require(y["select"] >= 0 and abs(y["total"] - r["common"] - y["select"]) < 1e-8,
                 "Compression time mismatch")
        yield b, y


def request_rows(source, spec, quality=None):
    """Replay recorded trajectories. Times in the per-budget CSV are milliseconds."""
    from .protocol import BUDGETS

    docs, arms, repeats = spec["docs"], spec["arms"], spec["repeats"]
    _require(bool(docs and arms) and len(set(arms)) == len(arms) and repeats > 0, "Invalid run")
    schedule = _schedule(len(docs), arms, repeats, spec["seed"])
    _require(schedule == spec["schedule"], "Unexpected schedule")
    _require(len(list(source.glob("row_*.json"))) == len(schedule), "Incomplete or mixed run")
    seen = {}
    for t, (rep, i, arm) in enumerate(schedule):
        doc = docs[i]
        obj = json.loads((source / f"row_{t:04d}.json").read_text())
        _require(obj["key"] == [rep, i, arm] and obj["start"] < obj["end"], "Invalid trajectory")
        _require(not obj["before"] and not obj["after"], "GPU concurrency detected")
        _require(len(set(doc["sids"])) == len(doc["sids"]) in (1, 2), "Invalid document pair")
        modes = MODES if len(doc["sids"]) == 2 else MODES[:1]
        _require(tuple(r["mode"] for r in obj["rows"]) == modes, "Unexpected cache modes")
        for r in obj["rows"]:
            sid = r["sid"]
            state = _identity(r)
            _require(seen.setdefault((sid, arm), state) == state,
                     f"Scores or selection changed across cache paths or repeats for {sid} / {arm}")
            for b, y in _measurements(r, doc, arm, BUDGETS):
                qa_ok = score_ok = None
                if quality is not None:
                    selection, text, hashes = quality[sid, arm, b]
                    qa_ok = int(y["selection"] == selection and y["text"] == text)
                    score_ok = int(r["score_sha"] == hashes)
                yield dict(rep=rep, doc=doc["doc"], task=doc["task"], tokens=doc["n"], arm=arm,
                           sid=sid, mode=r["mode"], budget=b, selected=y["selected"],
                           matches_qa=qa_ok, scores_identical=score_ok, total_ms=1000 * y["total"],
                           **{s + "_ms": 1000 * r["times"][s] for s in STAGES},
                           select_ms=1000 * y["select"], kv_MiB=r["kv_bytes"] / 2**20,
                           background_KiB=r["background_bytes"] / 2**10,
                           peak_alloc_MiB=r["peak_alloc"] / 2**20,
                           extra_alloc_MiB=(r["peak_alloc"] - r["base_alloc"]) / 2**20,
                           extra_suffix_tokens=r["extra_tokens"])


def summarize(source, out, quality=None):
    spec = json.loads((source / "spec.json").read_text())
    rows = list(request_rows(source, spec, quality))
    checked = dict(trajectories=len(spec["schedule"]), repetitions=spec["repeats"],
                   per_budget_rows=len(rows), unique_sids=len({r["sid"] for r in rows}),
                   cache_paths_and_repetitions_equal=True,
                   excluded=len(list(source.glob("excluded_*.json"))))
    if quality is not None:
        checked["matching_qa_selection_and_text"] = sum(r["matches_qa"] for r in rows)
        checked["matching_qa_scores"] = sum(r["scores_identical"] for r in rows)
    if (source / "gpu.csv").is_file():
        with (source / "gpu.csv").open() as f:
            samples = [x for x in csv.reader(f) if len(x) == 5]
        _require(samples, "No nvidia-smi samples")
        util = [int(x[2]) for x in samples]
        checked.update(gpu_samples=len(samples), gpu_util_mean=statistics.mean(util),
                       gpu_util_median=statistics.median(util),
                       max_smi_used_MiB=max(int(x[3]) for x in samples))
    out.mkdir(parents=True, exist_ok=True)
    partial = out / "requests.partial"
    with partial.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    partial.replace(out / "requests.csv")
    _save(out / "verified.json", checked)
    print(json.dumps(checked, indent=2))
    if quality is not None:
        _require(all(r["matches_qa"] and r["scores_identical"] for r in rows),
                 "Timing and QA disagree. Inspect requests.csv before comparing results.")


def cpu_check(arms):
    """Exercise full chunks and a short tail without downloading data or weights."""
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from .protocol import BUDGETS, digest, suffix

    class Bytes:
        @staticmethod
        def encode(text, **kwargs):
            return list(text.encode())

        @staticmethod
        def decode(ids, **kwargs):
            return bytes(ids).decode()

    config = Qwen2Config(vocab_size=256, hidden_size=32, intermediate_size=48,
                         num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                         attn_implementation="sdpa")
    model = Qwen2ForCausalLM(config).eval()
    tok = Bytes()
    text = ("Two trains left Rome on Tuesday. " * 40)[:1224]
    name = "multifieldqa_en"
    prompts = ("Where did the trains depart?", "When did they leave?")
    questions = [dict(sid=str(i), input=q, sha=digest(suffix(tok, name, q)))
                 for i, q in enumerate(prompts)]
    doc = dict(dataset=name, doc=_sha(text.encode()), text=text, ids=tok.encode(text),
               eligible=len(text) // 16 * 16, qs=questions)
    compact = dict(n=len(text), sids=["0", "1"])
    with torch.inference_mode():
        for arm in arms:
            for row in _trajectory(model, tok, doc, arm, BUDGETS):
                list(_measurements(row, compact, arm, BUDGETS))
    print(f"CPU check passed for {len(arms)} arms, four cache modes and two budgets.")


def main():
    from .protocol import MAIN, METHODS, MODEL

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("runs/calibration"))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--arms", type=int, choices=[6, 12], default=12)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--cpu-check", action="store_true", help="Run a small offline Qwen2 test")
    action.add_argument("--summarize-only", action="store_true", help="Verify existing timing records")
    parser.add_argument("--rows", type=Path, help="Read archived spec.json and rows for --summarize-only")
    parser.add_argument("--verify-qa", action="store_true", help="Compare scores and selections to work/vectors")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.rows and not args.summarize_only:
        parser.error("--rows requires --summarize-only")
    out = args.work / "timing"
    source = args.rows or out
    if args.summarize_only and not args.verify_qa:
        summarize(source, out)
        return

    import torch
    from transformers import AutoTokenizer

    torch.manual_seed(SEED)
    arms = list(MAIN if args.arms == 6 else METHODS)
    if args.cpu_check:
        torch.set_num_threads(min(4, torch.get_num_threads()))
        cpu_check(arms)
        return
    from .prepare import DOCS_SHA

    _require(_sha((args.work / "docs.jsonl").read_bytes()) == DOCS_SHA,
             "Recreate the input cohort with experiments.calibration.prepare")
    tok = AutoTokenizer.from_pretrained(args.model)
    docs = _documents(args.work / "docs.jsonl", tok)
    if not args.summarize_only:
        device = torch.device("cuda", torch.cuda.current_device())
        gpu = _device_uuid(device)
        if _foreign(gpu):
            raise RuntimeError(f"GPU {gpu} has another compute process")
        out.mkdir(exist_ok=True, parents=True)
        with torch.inference_mode():
            _run(out, args, tok, docs, arms, device, gpu)
    recorded = json.loads((source / "spec.json").read_text())["arms"]
    qa = _quality(args.work, tok, docs, recorded) if args.verify_qa else None
    summarize(source, out, qa)


if __name__ == "__main__":
    main()
