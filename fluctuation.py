"""Fluctuation scale: same-frame distances and nearest-neighbour distances by frame survival.

Same-frame pairs : distance of every pair of crops from one frame.
Nearest neighbour: for each crop, the smallest distance to another crop of the same frame.
Survival         : registered crops of a frame / all crops cut from it.
T1               : 97.5th percentile of the nearest-neighbour distance in frames that keep more than 40 %
                   of their crops (row 'above 40 %' of nn_survival.csv, read by representatives.py).

Run from the root folder: python fluctuation.py
Inputs : Dataframes/df_fp_FP01.csv (registered crops), Dataframes/df_GATE_gini.csv (all crops)
Outputs: Dataframes/nn_distances.csv, Dataframes/nn_survival.csv
"""
import numpy as np, pandas as pd
from datapath import DATAPATH            # kept for consistency with the other scripts; no files read from it here
from distance import FP, unit, c1

DF = 'Dataframes/'
Q, SURV_MIN = 97.5, 0.4
BINS = [0, 0.2, 0.4, 0.6, 0.8, 1.0]

df = pd.read_csv(DF + 'df_fp_FP01.csv'); X = unit(df[FP].to_numpy())
total = pd.read_csv(DF + 'df_GATE_gini.csv').groupby('uid').size()

same, rows = [], []
for uid, idx in df.groupby('uid').indices.items():
    if len(idx) < 2: continue
    D = c1(X[idx])
    same.append(D[np.triu_indices(len(idx), 1)])
    np.fill_diagonal(D, np.inf)
    rows.append(pd.DataFrame({'address': df.address.values[idx], 'uid': uid, 'n_in_frame': len(idx),
                              'n_total': total[uid], 'd_nn': D.min(1)}))
same = np.concatenate(same)
nn = pd.concat(rows, ignore_index=True)
nn['surv'] = nn.n_in_frame / nn.n_total

def summary(g):
    return pd.Series({'frames': g.uid.nunique(), 'crops': len(g),
                      'median': g.d_nn.median(), 'p97.5': np.percentile(g.d_nn, Q)})

tab = nn.groupby(pd.cut(nn.surv, BINS), observed=True).apply(summary)
tab.index = [f'{100 * b.left:.0f}-{100 * b.right:.0f} %' for b in tab.index]
tab.loc[f'above {100 * SURV_MIN:.0f} %'] = summary(nn[nn.surv > SURV_MIN])
tab.loc['all'] = summary(nn)

print(f'same-frame pairs: {len(same)}, median {np.median(same):.1f} deg, '
      + ', '.join(f'{p:g}th {np.percentile(same, p):.1f}' for p in (95, 97.5, 99)) + ' deg')
print(tab.round(1).to_string())
print(f"T1 = {tab.loc['above 40 %', 'p97.5']:.2f} deg")
nn.to_csv(DF + 'nn_distances.csv', index=False)
tab.to_csv(DF + 'nn_survival.csv')
