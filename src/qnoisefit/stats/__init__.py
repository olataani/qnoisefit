"""Statistics for bounded observations, independent of any application."""
from .api import fit_noise_model, compare_noise_models, NoiseModel, AVAILABLE_MODELS
from .registry import registry, ModelRegistry, FittedLaw, UnsupportedCapability
from .distributions import BoundedDistribution, fit_distribution
