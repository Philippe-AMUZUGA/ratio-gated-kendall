"""Manual n=20,000 single-gate timing; not part of the pytest suite."""
from time import perf_counter
import numpy as np
from rgkendall import tau_g

rng = np.random.default_rng(2026)
a = rng.normal(6, 1, 20_000)
b = a + rng.normal(0, 0.4, len(a))
start = perf_counter()
result = tau_g(a, b, g=0.1)
elapsed = perf_counter() - start
print(f"n=20000: {elapsed:.6f} s, tau={result.tau:.12g}, C={result.C}, D={result.D}")
