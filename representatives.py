"""Fluctuation removal and library labels.

Fluctuation removal: complete linkage of all registered crops at T1; each group becomes a crop
                     representative with the group mean as its fingerprint.
Labels             : for each library entry, its nearest representative and the representatives within L.

Run from the root folder after fluctuation.py and library.py: python representatives.py
Inputs : Dataframes/df_fp_FP01.csv, df_fp_sim_FP01.csv, nn_survival.csv (T1), library_distances_C1.csv (L)
Outputs: Dataframes/level1_T1.csv (address, uid, level1), representatives.csv (level1, crops, frames, fp1..fp9),
         library_labels.csv
"""
import numpy as np, pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from datapath import DATAPATH            # kept for consistency with the other scripts; no files read from it here
from distance import FP, unit, c1, group_mean

DF = 'Dataframes/'
T1 = pd.read_csv(DF + 'nn_survival.csv', index_col=0).loc['above 40 %', 'p97.5']
Dl = pd.read_csv(DF + 'library_distances_C1.csv', index_col=0)
tips = [n for n in Dl.index if n.split()[0] in ('CO3', 'Ca', 'OH')]
L = Dl.loc[tips, tips].where(~np.eye(len(tips), dtype=bool)).min().min()

df = pd.read_csv(DF + 'df_fp_FP01.csv'); X = unit(df[FP].to_numpy())
df['level1'] = fcluster(linkage(squareform(c1(X), checks=False), 'complete'), T1, 'distance')
df[['address', 'uid', 'level1']].to_csv(DF + 'level1_T1.csv', index=False)

g = df.groupby('level1'); keys = np.array(list(g.groups))
M = np.vstack([group_mean(X[g.indices[k]]) for k in keys])
rep = pd.DataFrame(M, columns=FP)
rep.insert(0, 'level1', keys); rep.insert(1, 'crops', g.size().values); rep.insert(2, 'frames', g.uid.nunique().values)
rep.to_csv(DF + 'representatives.csv', index=False)
print(f'T1 = {T1:.2f} deg: {len(df)} crops -> {len(rep)} representatives; '
      f'{(rep.crops == 1).sum()} single crops, {(rep.frames == 1).sum()} from one frame')

lib = pd.read_csv(DF + 'df_fp_sim_FP01.csv'); name = list(Dl.index)
D = c1(M, unit(lib[FP].to_numpy()))
rows = []
for j, n in enumerate(name):
    i0 = D[:, j].argmin(); near = D[:, j] < L
    rows.append(dict(entry=n, nearest_d=D[i0, j], nearest_crops=rep.crops[i0], nearest_frames=rep.frames[i0],
                     within_L=int(near.sum()), crops_within_L=int(rep.crops[near].sum())))
lab = pd.DataFrame(rows); lab.to_csv(DF + 'library_labels.csv', index=False)
print(f'L = {L:.2f} deg'); print(lab.round(1).to_string(index=False))

col = {n: j for j, n in enumerate(name)}
both = (D[:, col['CO3 L1']] < L) & (D[:, col['Ca L1']] < L)
expl = (D[:, [col[n] for n in tips]] < L).any(1)
sta = (D[:, [col['STA L1'], col['STA L2']]] < L).any(1)
print(f'within L of both CO3 L1 and Ca L1: {both.sum()} representatives, {rep.crops[both].sum()} crops')
print(f'explicit-tip labelled: {expl.sum()} representatives, {rep.crops[expl].sum()} crops '
      f'({100 * rep.crops[expl].sum() / len(df):.1f} % of crops)')
print(f'STA labelled: {sta.sum()} representatives, {rep.crops[sta].sum()} crops, {(sta & expl).sum()} also explicit')
