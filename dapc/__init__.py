"""Lightweight public interface. Metric and replay commands do not load a model."""

__all__ = ["DAPCConfig", "DAPCCompressor"]


def __getattr__(name):
    if name in __all__:
        from .compressor import DAPCCompressor, DAPCConfig
        return {"DAPCConfig": DAPCConfig, "DAPCCompressor": DAPCCompressor}[name]
    raise AttributeError(name)
