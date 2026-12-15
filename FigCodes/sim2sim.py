"""Distances between the entries of the reference library.

Heat map of the distance d between the explicit tip models, the STA and the four experimental library images, with
the value in each cell. White lines separate the explicit tips, the STA and the experimental entries.

Inputs : Dataframes/library_distances_C1.csv (written by library.py)
Outputs: figures/Sim2Sim_C1.{pdf,svg,png}
Run from the root folder: python FigCodes/sim2sim.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # root folder
from datapath import DATAPATH            # kept for consistency with the other scripts; no files read from it here

import pandas as pd
import matplotlib.pyplot as plt

DF, OUT = 'Dataframes/', 'figures/'
VMAX = 90
CUTS = (6, 8)                            # after OH L2 and after STA L2

plt.rcParams.update({'font.family': 'serif',
                     'font.serif': ['Liberation Serif', 'STIXGeneral', 'Times New Roman'],
                     'mathtext.fontset': 'stix', 'font.size': 9, 'svg.fonttype': 'none'})


def label(name):
    """'CO3 L1' -> 'CO$_3$ tip L1', 'Ca L2' -> 'Ca tip L2', 'STA L1' unchanged, 'Exp L3' -> 'Exp. L3'."""
    model, layer = name.split()
    if model == 'Exp':
        return f'Exp. {layer}'
    if model == 'STA':
        return name
    return f"{model.replace('CO3', 'CO$_3$')} tip {layer}"


D = pd.read_csv(DF + 'library_distances_C1.csv', index_col=0)
n = len(D)
fig, ax = plt.subplots(figsize=(4.9, 4.3))
im = ax.imshow(D.to_numpy(), cmap='magma', vmin=0, vmax=VMAX)
for i in range(n):
    for j in range(n):
        v = D.iat[i, j]
        ax.text(j, i, f'{v:.1f}', ha='center', va='center', fontsize=6.5,
                color='k' if v > 0.6 * VMAX else 'w')
for c in CUTS:
    ax.axhline(c - 0.5, color='w', lw=2.5)
    ax.axvline(c - 0.5, color='w', lw=2.5)
labels = [label(s) for s in D.index]
ax.set_xticks(range(n), labels, rotation=90)
ax.set_yticks(range(n), labels)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03, shrink=0.75)
cb.set_label('distance $d$ (deg)')
for ext in ('pdf', 'svg', 'png'):
    fig.savefig(os.path.join(OUT, f'Sim2Sim_C1.{ext}'), bbox_inches='tight', dpi=300)
