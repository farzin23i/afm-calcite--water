"""TriMap of the contrast families.

Two maps, to compare before choosing one for the paper:
  reps  : the crop representatives (one point per representative, marker area ~ its crops)
  crops : all registered crops (one point per crop)
Colours: the families shown in the main text (marked shown in family_spans.csv), all other families grey.
No library markers.

Distance : C1, angle (deg) between squared fingerprints, minimised over the mirror (sites 3<->4, 6<->7).
TriMap   : 12 inliers, 4 outliers, 3 random triplets per point, start from classical scaling of the
           same distances (as in the Methods), seed 23.
Run from the root folder:  python FigCodes/trimap_families.py reps   (or crops)
Inputs   : Dataframes/df_fp_FP01.csv, families_30-50.csv, family_spans.csv
Outputs  : figures/trimap_<mode>.{svg,pdf,png}, Dataframes/trimap_<mode>.npy (layout)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # root folder
import numpy as np, pandas as pd
import matplotlib as mpl, matplotlib.pyplot as plt, matplotlib.patheffects as pe
import trimap
from datapath import DATAPATH            # kept for consistency with the other scripts; no files read from it here

DF = 'Dataframes/'
OUT = 'figures/'
LABELS, TABLE = 'families_30-50.csv', 'family_spans.csv'
SEED = 23
FP = [f'fp{i}' for i in range(1, 10)]
MIR = [0, 1, 3, 2, 4, 6, 5, 7, 8]
HUE = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#4a3aa7', '#a23b3b']
GREY = '#c8c8c8'

mpl.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'Times New Roman'],
                     'mathtext.fontset': 'stix', 'font.size': 7, 'axes.linewidth': 0.6, 'svg.fonttype': 'none'})

def unit(X): return X / np.linalg.norm(X, axis=-1, keepdims=True)

def c1(X):
    U = unit(X**2)
    D = np.degrees(np.arccos(np.clip(np.maximum(U @ U.T, U @ U[:, MIR].T), -1, 1)))
    np.fill_diagonal(D, 0); return D.astype(np.float32)

def group_mean(X):
    flip = unit(X[:, MIR]**2) @ unit(X[0]**2) > unit(X**2) @ unit(X[0]**2)
    return unit(np.where(flip[:, None], X[:, MIR], X).mean(0))

class Init(np.ndarray):                                   # works around the package's string check on the start layout
    def __eq__(self, other): return False if isinstance(other, str) else super().__eq__(other)
    def __bool__(self): return True

def layout(D):
    J = np.eye(len(D)) - 1 / len(D)                       # start layout: classical scaling
    w, v = np.linalg.eigh(-0.5 * J @ (D.astype(float) ** 2) @ J)
    Y0 = v[:, -2:] * np.sqrt(np.maximum(w[-2:], 0)); Y0 = 0.01 * Y0 / Y0.std()
    np.random.seed(SEED)
    return trimap.TRIMAP(n_inliers=12, n_outliers=4, n_random=3, use_dist_matrix=True) \
                 .fit_transform(D, init=Y0.astype(np.float32).view(Init))

def main(mode):
    df = pd.read_csv(os.path.join(DF, 'df_fp_FP01.csv')).merge(
        pd.read_csv(os.path.join(DF, LABELS))[['address', 'level1', 'family']], on='address')
    X = unit(df[FP].to_numpy())
    if mode == 'reps':
        keys, inv, n = np.unique(df.level1, return_inverse=True, return_counts=True)
        P = np.vstack([group_mean(X[inv == r]) for r in range(len(keys))])
        fam = df.groupby('level1').family.first().loc[keys].to_numpy()
        size = 1.5 * np.sqrt(n)
    else:
        P, fam, n = X, df.family.to_numpy(), np.ones(len(X), int); size = np.full(len(X), 1.5)
    Yd = layout(c1(P))
    np.save(os.path.join(DF, f'trimap_{mode}.npy'), Yd)

    tab = pd.read_csv(os.path.join(DF, TABLE), index_col=0)
    shown = sorted(tab.index[tab.shown]); col = {k: HUE[i] for i, k in enumerate(shown)}
    share = df.family.value_counts(normalize=True)

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    o = np.argsort(-n); o = np.concatenate([o[~np.isin(fam[o], shown)], o[np.isin(fam[o], shown)]])  # grey underneath
    ax.scatter(Yd[o, 0], Yd[o, 1], s=size[o], lw=0, alpha=0.8, rasterized=True,
               c=[col.get(k, GREY) for k in fam[o]])
    for k in shown:
        m = fam == k
        ax.text(*np.average(Yd[m], 0, weights=n[m]), str(k), fontsize=8, fontweight='bold', ha='center',
                va='center', path_effects=[pe.withStroke(linewidth=2, foreground='white')])
    h = [plt.Line2D([], [], ls='', marker='o', ms=4, color=col[k], label=f'F{k} ({100 * share[k]:.1f} %)') for k in shown]
    h.append(plt.Line2D([], [], ls='', marker='o', ms=4, color=GREY,
                        label=f'other ({100 * share[~share.index.isin(shown)].sum():.1f} %)'))
    ax.legend(handles=h, frameon=False, fontsize=6.5, loc='center left', bbox_to_anchor=(1.0, 0.5))
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect('equal')
    os.makedirs(OUT, exist_ok=True)
    for ext in ('svg', 'pdf', 'png'):
        fig.savefig(os.path.join(OUT, f'trimap_{mode}.{ext}'), bbox_inches='tight', dpi=300)
    plt.close(fig)

if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'reps')
