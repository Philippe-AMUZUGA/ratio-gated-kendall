"""Run from any directory after installing rgkendall."""
from pathlib import Path
import pandas as pd
from rgkendall import tau_g, g_star

data = pd.read_csv(Path(__file__).with_name("example_welded_joints.csv"))
a, b = data.log10N_measured, data.log10N_predicted
for g in (0, 0.1, 0.5, 1.0):
    result = tau_g(a, b, g)
    print(f"g={g:g}: tau={result.tau:.12g}, concordance={result.concordance:.12g}, "
          f"C={result.C}, D={result.D}, pred_ties={result.pred_ties}, n_comparable={result.n_comparable}")
for target in (0.9, 1.0):
    print(f"g_star(tau={target:g}, min_pairs=50)={g_star(a, b, target, min_pairs=50)}")
