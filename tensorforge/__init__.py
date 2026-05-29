"""TensorForge -- GPU inference platform."""

__version__ = "0.1.0"
__author__ = "redfieldcapt-cell"

from tensorforge.inference.engine import InferenceEngine
from tensorforge.config.settings import ForgeConfig, load_config

__all__ = ["InferenceEngine", "ForgeConfig", "load_config"]
