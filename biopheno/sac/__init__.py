"""Public single-instance SAC interface."""

from .config import SACConfig
from .extractor import extract_sac
from .feature_registry import feature_catalog


__all__ = ["SACConfig", "extract_sac", "feature_catalog"]
