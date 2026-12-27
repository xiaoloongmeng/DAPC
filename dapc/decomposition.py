"""Signed attention effects on aligned question × order × source-token arrays."""
from itertools import combinations

import numpy as np


def align(values, new_to_original):
    """Scatter each order back to source positions. Leading axes are optional."""
    a = np.asarray(values)
    index = np.asarray(new_to_original)
    if (index.ndim != 2 or index.shape != a.shape[-2:]
            or not np.issubdtype(index.dtype, np.integer)
            or not np.all(np.sort(index, axis=-1) == np.arange(index.shape[-1]))
            or not np.array_equal(index[0], np.arange(index.shape[-1]))):
        raise ValueError("Expected position bijections starting with the original order")
    return np.take_along_axis(a, np.broadcast_to(index.argsort(axis=-1), a.shape), axis=-1)


def _grid(values):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 3 or min(x.shape) < 2 or not np.isfinite(x).all():
        raise ValueError("Expected a finite questions × orders × tokens array")
    return x


def decompose_three(values):
    """Return signed I, S and Q per source token, for query zero in order zero."""
    x = _grid(values)
    background = x.mean(axis=0)
    intrinsic = background.mean(axis=0)
    return {"I": intrinsic, "S": background[0] - intrinsic, "Q": x[0, 0] - background[0]}


def decompose(values):
    """Optional four-component analysis. Split Q across orders and preserve its sign."""
    x = _grid(values)
    background = x.mean(axis=0)
    residual = x[0] - background
    intrinsic = background.mean(axis=0)
    response = residual.mean(axis=0)
    return {
        "I": intrinsic,
        "S": background[0] - intrinsic,
        "R": response,
        "D": residual[0] - response,
    }


def variance_shares(values):
    """Balanced ANOVA on the supplied grid, separate from the signed token scores.

    q = question, p = order, t = token identity. Squared orthogonal terms
    are averaged over cells including repetitions over the omitted axes.
    """
    x = _grid(values)
    effects = {(): x.mean()}
    total = x.var()
    if total == 0:
        raise ValueError("Variance shares are undefined for a constant grid")
    shares = {}
    for k in (1, 2, 3):
        for axes in combinations(range(3), k):
            excluded = tuple(i for i in range(3) if i not in axes)
            term = x.mean(axis=excluded, keepdims=True)
            for subset, lower in effects.items():
                if set(subset).issubset(axes):
                    term = term - lower
            effects[axes] = term
            shares["".join("qpt"[i] for i in axes)] = float(np.mean(term**2) / total)
    return shares
