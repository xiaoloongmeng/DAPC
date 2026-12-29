"""DAPC prompt compression. Model dependencies load only when a compressor is created."""
from .compressor import DAPCCompressor, DAPCConfig

__all__ = ["DAPCConfig", "DAPCCompressor"]
