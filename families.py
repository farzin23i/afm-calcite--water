"""Contrast families of the crop representatives (consensus) and the window shift.

Consensus   : representative means fixed (representatives.csv); 100 resamples of 80 % of the frames; a
              representative takes part when at least one of its crops lies in a kept frame; average linkage
              of the taking-part means cut every 2.5 deg over the window; co-occurrence A_ij = cuts in which
              i and j share a group / cuts in which both take part; families by complete linkage on 1 - A_ij
              cut at 0.5. Families numbered by size (1 = largest), labels per crop.
Window shift: the same consensus for a 20 deg window with lower edges from 15 to 45 deg in 2.5 deg steps
              (used by family_tables.py for the stable spans).
Every consensus is saved in Dataframes/consensus_cache/<lo>-<hi>.npy and reused, so a stopped job can be
restarted and continues where it stopped.

Run from the root folder after representatives.py: sbatch run-clu.sh
Inputs : Dataframes/representatives.csv, level1_T1.csv, df_fp_FP01.csv
Outputs: Dataframes/families_30-50.csv (address, uid, session, Dataset, level1, family), consensus_cache/
"""
import os, numpy as np, pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from datapath import DATAPATH            # kept for consistency with the other scripts; no files read from it here
from distance import FP, SEED, c1

DF = 'Dataframes/'
RANGE = (30, 50)                                     # family range (deg)
WIDTH, LOS = 20, np.arange(15, 45 + 1e-9, 2.5)       # window shift: width and lower edges (deg)
RUNS, KEEP, AGREE, STEP = 100, 0.8, 0.5, 2.5
CACHE = DF + 'consensus_cache/'; os.makedirs(CACHE, exist_ok=True)

rep = pd.read_csv(DF + 'representatives.csv')
crops = pd.read_csv(DF + 'level1_T1.csv').merge(
    pd.read_csv(DF + 'df_fp_FP01.csv')[['address', 'session', 'Dataset']], on='address')
r = pd.Series(np.arange(len(rep)), index=rep.level1)[crops.level1].to_numpy()   # representative of each crop
m = len(rep); D = c1(rep[FP].to_numpy())
frame = crops.uid.to_numpy(); fr = np.unique(frame)


def consensus(lo, hi):
    path = f'{CACHE}{lo:g}-{hi:g}.npy'
    if os.path.exists(path): return np.load(path)
    rng = np.random.default_rng(SEED); tog = np.zeros((m, m)); both = np.zeros((m, m))
    for _ in range(RUNS):
        i = np.unique(r[np.isin(frame, rng.choice(fr, int(KEEP * len(fr)), replace=False))])
        Z = linkage(squareform(D[np.ix_(i, i)], checks=False), 'average')
        P = np.zeros((m, m), bool); P[np.ix_(i, i)] = True
        for t in np.arange(lo, hi + 1e-9, STEP):
            l = np.full(m, -1); l[i] = fcluster(Z, t, 'distance')
            both += P; tog += P & (l[:, None] == l[None, :])
    A = tog / np.maximum(both, 1); np.fill_diagonal(A, 1)
    lab = fcluster(linkage(squareform(1 - A, checks=False), 'complete'), 1 - AGREE, 'distance')[r]
    size = pd.Series(lab).value_counts()
    fam = pd.Series(np.arange(1, len(size) + 1), index=size.index)[lab].to_numpy()
    np.save(path, fam); print(f'consensus {lo:g}-{hi:g} done', flush=True)
    return fam


crops['family'] = consensus(*RANGE)
crops[['address', 'uid', 'session', 'Dataset', 'level1', 'family']].to_csv(
    DF + f'families_{RANGE[0]}-{RANGE[1]}.csv', index=False)
print(f"{crops.family.max()} families in {RANGE[0]}-{RANGE[1]} deg", flush=True)
for lo in LOS:
    consensus(lo, lo + WIDTH)
