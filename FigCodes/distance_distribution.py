"""Distance distribution of the registered crops (Figure fig:distances).

(a) Distribution of the distance d for pairs of crops from the same frame (line) and from different frames
    (shaded), logarithmic probability axis.
(b) Cumulative distribution of the same-frame pairs, cut to 0-40 deg and fractions 0.8-1.0, with the 95th, 97.5th and
    99th percentiles marked.

Distance : C1, angle (deg) between squared unit-length fingerprints, minimised over the mirror (sites 3<->4, 6<->7).
Inputs   : Dataframes/df_fp_FP01.csv
Output   : figures/distance_distribution.{svg,pdf,png}
Run from the root folder: python FigCodes/distance_distribution.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # root folder
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
from datapath import DATAPATH            # kept for consistency with the other scripts; no files read from it here

DF, OUT = 'Dataframes/', 'figures/'
FP = [f'fp{i}' for i in range(1, 10)]
MIR = [0, 1, 3, 2, 4, 6, 5, 7, 8]
PCT = (95, 97.5, 99)
BLUE, ORANGE = '#2a78d6', '#eb6834'

mpl.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'Times New Roman'],
                     'mathtext.fontset': 'stix', 'font.size': 7, 'axes.linewidth': 0.6, 'svg.fonttype': 'none'})

def unit(X): return X / np.linalg.norm(X, axis=-1, keepdims=True)

def c1(X):
    """Angle (deg) between squared fingerprints, at the better of the two mirror orientations."""
    U = unit(X**2).astype(np.float32)
    D = np.degrees(np.arccos(np.clip(np.maximum(U @ U.T, U @ U[:, MIR].T), -1, 1)))
    np.fill_diagonal(D, 0); return D

def frame_distances(df):
    D = c1(df[FP].to_numpy())
    f = df.uid.to_numpy(); iu = np.triu_indices(len(D), 1); same = f[iu[0]] == f[iu[1]]
    return D[iu][same], D[iu][~same]

def figure(s, d):
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.2, 2.2), gridspec_kw=dict(wspace=0.35))
    bins = np.arange(0, 92, 2)
    a.hist(d, bins, density=True, histtype='stepfilled', color=ORANGE, alpha=0.35, lw=0,
           label=f'different frames ({len(d):,} pairs)')
    a.hist(s, bins, density=True, histtype='step', color=BLUE, lw=1.1, label=f'same frame ({len(s):,} pairs)')
    a.set_yscale('log'); a.set_xlim(0, 90); a.set_xticks(range(0, 91, 15))
    a.set_xlabel('distance $d$ (°)'); a.set_ylabel('probability density')
    a.legend(frameon=False, fontsize=6, loc='upper right')

    x = np.sort(s); y = np.arange(1, len(x) + 1) / len(x)
    b.plot(x, y, color=BLUE, lw=1.1)
    for p in PCT:
        v = np.percentile(s, p)
        b.plot([v, v], [0.8, p / 100], color='0.4', lw=0.6, ls='--')
        b.plot([0, v], [p / 100, p / 100], color='0.4', lw=0.6, ls='--')
        b.text(v + 0.8, p / 100 - 0.004, f'{p:g}%: {v:.1f}', fontsize=6, va='top')
    b.set_xlim(0, 40); b.set_ylim(0.8, 1.0); b.set_xticks(range(0, 41, 10))
    b.set_xlabel('same-frame distance $d$ (°)'); b.set_ylabel('cumulative fraction of pairs')

    for ax, t in ((a, '(a)'), (b, '(b)')):
        for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
        ax.tick_params(length=2, pad=1.5, labelsize=6)
        ax.text(-0.22, 1.02, t, transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom')
    os.makedirs(OUT, exist_ok=True)
    for ext in ('svg', 'pdf', 'png'): fig.savefig(os.path.join(OUT, f'distance_distribution.{ext}'), dpi=300, bbox_inches='tight')
    plt.close(fig)

if __name__ == '__main__':
    df = pd.read_csv(os.path.join(DF, 'df_fp_FP01.csv'))
    s, d = frame_distances(df)
    print(f'{len(df)} crops; same frame {len(s)} pairs, median {np.median(s):.1f}, '
          + ', '.join(f'{p:g}th {np.percentile(s, p):.1f}' for p in PCT) + f' deg; different frames {len(d)} pairs')
    figure(s, d)
