"""Deterministic token and Anchor2Span selectors with independent boundary and rank scores."""
import math


# Order is part of the reader permutation. Each pair specifies boundary and rank.
METHODS = {
    "POSITIVE": (None, "A"), "tokN": (None, "N"), "NN": ("N", "N"),
    "tokQ": (None, "Q"), "NQ": ("N", "Q"), "QQ": ("Q", "Q"),
    "P1": ("P1", "P1"), "NA": ("NA", "NA"), "NP1": ("N", "P1"),
    "NNA": ("N", "NA"), "tokP1": (None, "P1"), "tokNA": (None, "NA"),
}


def scores(a, bases):
    """a and each single background are FP32. The three-reference mean is FP64."""
    import numpy as np

    a = np.asarray(a, dtype=np.float32)
    if a.ndim != 1:
        raise ValueError("Expected one query profile in source order")
    result = {"A": a}
    for key, background in bases.items():
        background = np.asarray(background, dtype=np.float64 if key == "Q" else np.float32)
        if background.shape != a.shape:
            raise ValueError(f"Misaligned background profile: {key}")
        if key == "Q":
            result[key] = .75 * (a.astype(float) - background)
        else:
            result[key] = a - background
    return result


def spans(boundaries, chunk_size=1024):
    """Close spans at the top 20% of each chunk's positions (inclusive).

    Unclosed tails remain candidates for the token fill step only.
    """
    import numpy as np

    if chunk_size < 1:
        raise ValueError("Expected a positive chunk size")
    for offset in range(0, len(boundaries), chunk_size):
        block = boundaries[offset:offset + chunk_size]
        count = min(len(block), max(2, int(.2 * len(block))))
        ends = np.argsort(-block, kind="stable")[:count]
        start = offset
        for i in sorted(ends.tolist()):
            end = offset + i + 1
            yield start, end
            start = end


def select(values, boundary, k, chunk_size=1024):
    """Rank spans by mean score, pack whole spans greedily, then fill and restore order."""
    import numpy as np

    values = np.asarray(values)
    if values.ndim != 1 or not 0 <= k <= len(values) or not np.isfinite(values).all():
        raise ValueError("Invalid budget or non-finite rank scores")
    if boundary is None:
        return sorted(np.argsort(-values, kind="stable")[:k].tolist())
    boundary = np.asarray(boundary)
    if boundary.ndim != 1 or len(boundary) != len(values) or not np.isfinite(boundary).all():
        raise ValueError("Invalid boundary scores")
    rank = values.tolist()
    candidates = sorted(spans(boundary, chunk_size),
                        key=lambda p: (-math.fsum(rank[p[0]:p[1]]) / (p[1] - p[0]), p[0]))
    kept = set()
    for start, end in candidates:
        if len(kept) + end - start <= k:
            kept.update(range(start, end))
        if len(kept) == k:
            break
    if len(kept) < k:
        extra = sorted((i for i in range(len(rank)) if i not in kept),
                       key=lambda i: (-rank[i], i))
        kept.update(extra[:k - len(kept)])
    return sorted(kept)


def select_method(profiles, method, k, *, eligible=None, chunk_size=1024):
    """Apply one of the fixed token or span policies to profiles from scores().

    Pass the full source length by default. The LongBench experiment limits
    selection to the last complete block of 16 tokens via eligible.
    """
    bound, rank = METHODS[method]
    n = len(profiles[rank])
    if eligible is None:
        eligible = n
    if not 0 <= eligible <= n or (bound is not None and len(profiles[bound]) != n):
        raise ValueError("Inconsistent source and eligible lengths")
    boundaries = None if bound is None else profiles[bound][:eligible]
    return select(profiles[rank][:eligible], boundaries, k, chunk_size)
