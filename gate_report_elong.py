"""Regenerate the elongation (roundness) criterion results from saved files.

    %run gate_report_elong.py {ROUND} Dataframes/df_GATE_elong.csv {ELONG_MAX}

ROUND is an inspection folder holding elong_key.csv and elong_labels.csv.
Label convention: call == "yes" means ELONGATED, i.e. the crop should be
rejected. The statistic is the amplitude-weighted mean aspect, so the gate
keeps crops with amean <= threshold.
"""
import sys
import numpy as np, pandas as pd

rnd, tab_csv, ELONG_MAX = sys.argv[1], sys.argv[2], float(sys.argv[3])
lab = pd.read_csv(f"{rnd}/elong_labels.csv")
key = pd.read_csv(f"{rnd}/elong_key.csv")
tab = pd.read_csv(tab_csv)
assert set(lab.id) == set(key.id), "key and labels differ"
d = lab.merge(key, on="id")
STAT = "amean"


def auc_low_good(good, bad):
    """AUC for 'low statistic = round'. 1.0 = perfect."""
    x = np.r_[good, bad]; y = np.r_[np.ones(len(good)), np.zeros(len(bad))]
    o = np.argsort(x); r = np.empty(len(x)); r[o] = np.arange(1, len(x) + 1)
    a = (r[y == 1].sum() - len(good) * (len(good) + 1) / 2) / (len(good) * len(bad))
    return 1 - a


def best_thr(good, bad):
    best = (0, None)
    for t in np.unique(np.r_[good, bad]):
        acc = ((good <= t).sum() + (bad > t).sum()) / (len(good) + len(bad))
        if acc > best[0]:
            best = (acc, t)
    return best[1], best[0]


pairs = d.groupby("address").filter(lambda x: len(x) > 1).groupby("address").call.nunique()
u = d.drop_duplicates("address")
print("LABELLING")
print(f"  unique crops {len(u)}   repeated {len(pairs)}")
print(f"  self-consistency  {(pairs == 1).sum()}/{len(pairs)} = {100*(pairs == 1).mean():.0f}%")
print("  calls: " + ", ".join(f"{k} {v}" for k, v in u.call.value_counts().items())
      + f"   ({100*(u.call == 'unsure').mean():.0f}% unsure)")

R = u.loc[u.call == "no",     STAT].values      # round  -> keep
E = u.loc[u.call == "yes",    STAT].values      # elongated -> reject
U = u.loc[u.call == "unsure", STAT].values
T, acc = best_thr(R, E)
print(f"\nELONGATION THRESHOLD   (round {len(R)}, elongated {len(E)}, unsure {len(U)})")
print(f"  AUC {auc_low_good(R, E):.3f}   threshold {T:.4f}")
# retention at the production limit, on all labels (repeats included), unsure left out
Rd = d.loc[d.call == "no",  STAT].values
Ed = d.loc[d.call == "yes", STAT].values
print(f"  at ELONG_MAX {ELONG_MAX}, all {len(Rd) + len(Ed)} labels (unsure left out): round kept {(Rd <= ELONG_MAX).sum()}/{len(Rd)} "
      f"= {100*(Rd <= ELONG_MAX).mean():.0f}%   elongated passed {(Ed <= ELONG_MAX).sum()}/{len(Ed)} "
      f"= {100*(Ed <= ELONG_MAX).mean():.0f}%   agreement {100*((Rd <= ELONG_MAX).sum() + (Ed > ELONG_MAX).sum())/(len(Rd) + len(Ed)):.0f}%")
print(f"  round     median {np.median(R):.3f}  ({np.quantile(R,.05):.3f}-{np.quantile(R,.95):.3f})")
print(f"  elongated median {np.median(E):.3f}  ({np.quantile(E,.05):.3f}-{np.quantile(E,.95):.3f})")
print(f"  unsure    median {np.median(U):.3f}  ({U.min():.3f}-{U.max():.3f})")

print(f"\n  for comparison, amax: AUC {auc_low_good(u.loc[u.call=='no','amax'].values, u.loc[u.call=='yes','amax'].values):.3f}")
print(f"  gini on the same crops: AUC {auc_low_good(-u.loc[u.call=='no','gini'].values, -u.loc[u.call=='yes','gini'].values):.3f}")

rng = np.random.default_rng(0)
print("\nPER-Dataset   (1000x bootstrap)")
for f, x in u.groupby("Dataset"):
    r_, e_ = x.loc[x.call == "no", STAT].values, x.loc[x.call == "yes", STAT].values
    if len(r_) < 3 or len(e_) < 3:
        print(f"  {f:<9} too few labels"); continue
    ts = [best_thr(rng.choice(r_, len(r_)), rng.choice(e_, len(e_)))[0] for _ in range(1000)]
    lo, hi = np.quantile(ts, [.025, .975])
    print(f"  {f:<9} round {len(r_):3d} elong {len(e_):3d}   AUC {auc_low_good(r_, e_):.3f}   "
          f"thr {np.median(ts):.3f}  95% CI [{lo:.3f}, {hi:.3f}]")

k = tab[STAT] <= ELONG_MAX
print(f"\nAPPLIED TO THE GINI-PASSING SET   (production {STAT} <= {ELONG_MAX}; label-optimised {T:.4f})")
print(f"  retained {k.sum()} of {len(tab)}  ({100*k.mean():.1f}%)")
for f, x in tab.groupby("Dataset"):
    print(f"    {f:<9} {(x[STAT] <= ELONG_MAX).sum():6d} / {len(x):6d}  ({100*(x[STAT] <= ELONG_MAX).mean():4.1f}%)")