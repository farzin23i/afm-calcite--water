"""Average-linkage dendrogram of the crop representatives, drawn from the groups at LEAF_CUT,
with the family range shaded (Figure fig:dendrogram). No family colours: the families come from
the consensus over the shaded range, not from a single cut of this tree.

Inputs : Dataframes/df_fp_FP01.csv, Dataframes/level1_T1.csv (address, level1)
Output : figures/dendrogram_families.{svg,pdf,png}
Run from the root folder: python FigCodes/dendrogram_families.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # root folder
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import squareform
from datapath import DATAPATH            # kept for consistency with the other scripts; no files read from it here

DF, OUT = 'Dataframes/', 'figures/'
LABELS = 'level1_T1.csv'
FAMILY_RANGE, LEAF_CUT = (30, 50), 20          # deg
FP = [f'fp{i}' for i in range(1, 10)]
MIR = [0, 1, 3, 2, 4, 6, 5, 7, 8]

def unit(X): return X / np.linalg.norm(X, axis=-1, keepdims=True)

def c1(A, B=None):
    """Angle (deg) between squared fingerprints, minimised over the mirror (sites 3<->4, 6<->7)."""
    B = A if B is None else B
    U, V = unit(A**2), unit(B**2)
    D = np.degrees(np.arccos(np.clip(np.maximum(U @ V.T, U @ V[:, MIR].T), -1, 1)))
    if B is A: np.fill_diagonal(D, 0)
    return D

def group_mean(X):
    """Mean fingerprint: members aligned by the mirror to the first one, averaged, renormalised."""
    flip = unit(X[:, MIR]**2) @ unit(X[0]**2) > unit(X**2) @ unit(X[0]**2)
    return unit(np.where(flip[:, None], X[:, MIR], X).mean(0))

def representatives():
    """Crops joined with their representative; one mean fingerprint per representative."""
    df = pd.read_csv(os.path.join(DF, 'df_fp_FP01.csv')).merge(
        pd.read_csv(os.path.join(DF, LABELS))[['address', 'level1']], on='address')
    X = unit(df[FP].to_numpy())
    keys, rep, n = np.unique(df.level1, return_inverse=True, return_counts=True)
    M = np.vstack([group_mean(X[rep == r]) for r in range(len(keys))])
    return df, X, keys, rep, n, M

if __name__ == '__main__':
    df, X, keys, rep, n, M = representatives()
    Z = linkage(squareform(c1(M), checks=False), 'average')
    p = int(fcluster(Z, LEAF_CUT, 'distance').max())          # number of groups at LEAF_CUT
    print(f'{len(M)} representatives, {p} groups at {LEAF_CUT} deg, top merge at {Z[-1, 2]:.1f} deg')
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'STIXGeneral'],
                         'font.size': 8, 'svg.fonttype': 'none'})
    fig, ax = plt.subplots(figsize=(5.2, 2.4))
    ax.axhspan(*FAMILY_RANGE, color='0.88', lw=0, zorder=0)
    dendrogram(Z, p=p, truncate_mode='lastp', no_labels=True, color_threshold=0, above_threshold_color='0.25', ax=ax)
    top = 10 * np.ceil(Z[-1, 2] / 10)
    ax.set_ylim(LEAF_CUT, top); ax.set_ylabel('threshold (°)'); ax.set_xticks([])
    ax.set_yticks(np.arange(LEAF_CUT, top + 1, 10))
    for s in ('top', 'right', 'bottom'): ax.spines[s].set_visible(False)
    fig.tight_layout(); os.makedirs(OUT, exist_ok=True)
    for ext in ('svg', 'pdf', 'png'): fig.savefig(os.path.join(OUT, f'dendrogram_families.{ext}'), bbox_inches='tight', dpi=300)