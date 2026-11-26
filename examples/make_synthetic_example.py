"""Generate the synthetic example table: 113 pairs in 11 series (fixed seed). No published data."""
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(2026)
sizes = [11, 3, 3, 10, 15, 6, 27, 14, 19, 3, 2]
rows = []
for k, n in enumerate(sizes, start=1):
    shift = rng.normal(-0.2, 0.1)
    measured = rng.uniform(4.8, 6.9, size=n)
    predicted = measured + shift + rng.normal(0.0, 0.22, size=n)
    rows += [(f"series_{k:02d}", round(float(a), 6), round(float(b), 6)) for a, b in zip(measured, predicted)]
frame = pd.DataFrame(rows, columns=["source", "log10N_measured", "log10N_predicted"])
frame.to_csv(Path(__file__).with_name("example_welded_joints.csv"), index=False)
print(len(frame), "rows")
