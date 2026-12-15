"""Regenerate the level-1 Gini gate results from the saved files.

    %run gate_report_gini.py {ROUND} Dataframes/df_GATE_gini.csv {G_MIN}

ROUND is an inspection folder holding gini_key.csv and gini_labels.csv.
"""
import sys
import numpy as np, pandas as pd

rnd, gate_csv, G_MIN = sys.argv[1], sys.argv[2], float(sys.argv[3])
lab  = pd.read_csv(f"{rnd}/gini_labels.csv")
key  = pd.read_csv(f"{rnd}/gini_key.csv")
gate = pd.read_csv(gate_csv)
assert set(lab.id) == set(key.id), "key and labels differ"
d = lab.merge(key, on="id")


def auc(pos, neg):
    x = np.r_[pos, neg]; y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    o = np.argsort(x); r = np.empty(len(x)); r[o] = np.arange(1, len(x) + 1)
    return (r[y == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def best_thr(pos, neg):
    best = (0, None)
    for t in np.unique(np.r_[pos, neg]):
        a = ((pos >= t).sum() + (neg < t).sum()) / (len(pos) + len(neg))
        if a > best[0]:
            best = (a, t)
    return best[1], best[0]


# ---- labelling ------------------------------------------------------------
pairs = d.groupby("address").filter(lambda x: len(x) > 1).groupby("address").lattice.nunique()
u = d.drop_duplicates("address")
print("LABELLING")
print(f"  unique crops {len(u)}   repeated {len(pairs)}")
print(f"  self-consistency  {(pairs == 1).sum()}/{len(pairs)} = {100*(pairs == 1).mean():.0f}%")
print("  calls: " + ", ".join(f"{k} {v}" for k, v in u.lattice.value_counts().items()))

# ---- threshold ------------------------------------------------------------
Y = u.loc[u.lattice == "yes", "gini"].values
N = u.loc[u.lattice == "no",  "gini"].values
U = u.loc[u.lattice == "unsure", "gini"].values
T, acc = best_thr(Y, N)
print(f"\nGINI THRESHOLD   (yes {len(Y)}, no {len(N)}, unsure {len(U)})")
print(f"  AUC {auc(Y, N):.3f}   threshold {T:.4f}")
# retention at the production threshold, on all labels (repeats included), unsure counted as no lattice
Yd = d.loc[d.lattice == "yes", "gini"].values
Nd = d.loc[d.lattice != "yes", "gini"].values
print(f"  at G_MIN {G_MIN}, all {len(d)} labels (unsure as no lattice): lattice kept {(Yd >= G_MIN).sum()}/{len(Yd)} "
      f"= {100*(Yd >= G_MIN).mean():.0f}%   others passed {(Nd >= G_MIN).sum()}/{len(Nd)} "
      f"= {100*(Nd >= G_MIN).mean():.0f}%   agreement {100*((Yd >= G_MIN).sum() + (Nd < G_MIN).sum())/len(d):.0f}%")
print(f"  unsure crops straddle it: median {np.median(U):.3f}  ({U.min():.3f}-{U.max():.3f})")

# ---- per-Dataset crossover -------------------------------------------------
rng = np.random.default_rng(0)
print("\nPER-Dataset CROSSOVER   (1000x bootstrap)")
for f, x in u.groupby("Dataset"):
    y = x.loc[x.lattice == "yes", "gini"].values
    n = x.loc[x.lattice == "no",  "gini"].values
    if len(y) < 3 or len(n) < 3:
        print(f"  {f:<9} too few labels"); continue
    ts = [best_thr(rng.choice(y, len(y)), rng.choice(n, len(n)))[0] for _ in range(1000)]
    lo, hi = np.quantile(ts, [.025, .975])
    print(f"  {f:<9} yes {len(y):3d} no {len(n):3d}   AUC {auc(y, n):.3f}   "
          f"thr {np.median(ts):.3f}  95% CI [{lo:.3f}, {hi:.3f}]")

# ---- applied to the full set ---------------------------------------------
k = gate.gini >= G_MIN
print(f"\nAPPLIED TO THE FULL SET   (production G_MIN {G_MIN}; label-optimised {T:.4f})")
print(f"  retained {k.sum()} of {len(gate)}  ({100*k.mean():.1f}%)")
for f, x in gate.groupby("Dataset"):
    print(f"    {f:<9} {(x.gini >= G_MIN).sum():6d} / {len(x):6d}  ({100*(x.gini >= G_MIN).mean():4.1f}%)")