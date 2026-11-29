"""General procedural example; no external data or quantum SDK."""
import numpy as np
from qnoisefit.stats import registry
from qnoisefit.applications.images.pipeline import simulate

rng = np.random.default_rng(42)
errors = rng.beta(2, 20, size=200)
fitted = {name: registry.fit(name, errors) for name in ("beta", "rmk", "ola", "empirical", "kde")}
q99 = {name: float(law.ppf(.99)) for name, law in fitted.items()}
assert all(0 <= q <= 1 for q in q99.values())
print("Synthetic q99 estimates:", q99)

image = np.arange(1, 17, dtype=float).reshape(4, 4)
ideal, noisy, amplitude_errors = simulate(image, "amplitude_damping", .1,
    repetitions=24, rng=np.random.default_rng(123))
assert noisy.shape == (24, 16)
assert np.all((amplitude_errors >= 0) & (amplitude_errors <= 1))
print("Trajectory/component error array:", amplitude_errors.shape)
# For inference, retain each trajectory as a group rather than treating its
# components as independent repeated experimental observations.
