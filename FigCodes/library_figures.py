"""Reference-library figures: simulated entries and experimental entries.

Each entry: the real-space crop (left, magma) and its descriptor (right,
viridis), both with origin='lower', no axes. The real-space panel can be cut to
a central window of view_nm (None = the whole 4 nm crop); the descriptor is
always computed from the whole crop. Data: simDesc_Crops_02.npz (keys tip,
dirctn, crop, desc), forward scans only.

Inputs : {DATAPATH}/simDesc_Crops_02.npz
Outputs: figures/library_simulations.{pdf,svg,png} (fig:ref_sim),
         figures/SI_library_exp_grid.{pdf,svg,png} (fig:ref_exp)
Run from the root folder: python FigCodes/library_figures.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # root folder
from datapath import DATAPATH            

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

NPZ = f'{DATAPATH}/simDesc_Crops_02.npz'
OUT = 'figures/'
PX_NM = 10 / 512       # nm per px, common resolution of all crops (Table 1)

plt.rcParams.update({'font.family': 'serif',
                     'font.serif': ['Liberation Serif', 'STIXGeneral', 'Times New Roman'],
                     'mathtext.fontset': 'stix', 'font.size': 9, 'svg.fonttype': 'none'})

WIDTH = 5.2            # in, text width
PAD = 0.08             # in, box padding around panels
GAP = 0.03             # in, gap between panels inside a box
BOXGAP = 0.08          # in, gap between boxes (about 2 mm)
LEFT = 0.75            # in, room for row titles
EDGE = 0.02            # in, margin so box lines are not clipped
# panel size shared by both figures: two boxes of pairs across the text width
S = (WIDTH - LEFT - EDGE - 2 * (2 * PAD + GAP) - BOXGAP) / 4


def load(npz=NPZ):
    """{tip: (crop, desc)} for every entry of the npz."""
    S_ = np.load(npz, allow_pickle=True)
    return {t: (c, d) for t, c, d in zip(S_['tip'], S_['crop'], S_['desc'])}


def central(img, view_nm):
    """Central view_nm x view_nm window of a real-space crop (None: unchanged)."""
    if view_nm is None:
        return img
    n = round(view_nm / PX_NM)
    y0, x0 = (img.shape[0] - n) // 2, (img.shape[1] - n) // 2
    return img[y0:y0 + n, x0:x0 + n]


def draw_pair(fig, x, y, s, crop, desc, view_nm):
    """Real-space crop and descriptor side by side; (x, y) lower left, s panel size, in inches."""
    W, H = fig.get_size_inches()
    for k, (img, cmap) in enumerate(((central(crop, view_nm), 'magma'), (desc, 'viridis'))):
        ax = fig.add_axes([(x + k * (s + GAP)) / W, y / H, s / W, s / H])
        ax.imshow(img, cmap=cmap, origin='lower', interpolation='nearest')
        ax.set_axis_off()


def rounded_box(fig, x0, y0, w, h):
    W, H = fig.get_size_inches()
    fig.patches.append(FancyBboxPatch((x0 / W, y0 / H), w / W, h / H,
                                      boxstyle=f'round,pad=0,rounding_size={0.08 / W}',
                                      transform=fig.transFigure, fill=False, lw=0.8, ec='k'))


def simulation_subplots(data, view_nm=None,
                        tips=('CO3Tip', 'CaTip', 'OHTip', 'STA'), layers=('_F1', '_F2'),
                        row_titles=(r'CO$_\mathbf{3}$ Tip', 'Ca Tip', 'OH Tip', 'STA'),
                        col_titles=('First hydration layer', 'Second hydration layer')):
    """One row per tip model, one box per hydration layer."""
    bw = 2 * S + GAP + 2 * PAD
    bh = len(tips) * S + (len(tips) - 1) * GAP + 2 * PAD
    bottom = 0.25
    fig = plt.figure(figsize=(WIDTH, bh + bottom + EDGE))
    W, H = fig.get_size_inches()
    x_left = LEFT + EDGE / 2
    for j, layer in enumerate(layers):
        x0 = x_left + j * (bw + BOXGAP)
        rounded_box(fig, x0, bottom, bw, bh)
        for i, tip in enumerate(tips):
            y = bottom + PAD + (len(tips) - 1 - i) * (S + GAP)
            draw_pair(fig, x0 + PAD, y, S, *data[tip + layer], view_nm)
        fig.text((x0 + bw / 2) / W, (bottom - 0.06) / H, col_titles[j], ha='center', va='top')
    for i, t in enumerate(row_titles):
        y = bottom + PAD + (len(tips) - 1 - i) * (S + GAP) + S / 2
        fig.text((x_left - 0.08) / W, y / H, t, ha='right', va='center', fontweight='bold')
    return fig


def experimental_subplots(data, view_nm=None, entries=tuple(f'Exp1_L{i}' for i in range(1, 5))):
    """2 x 2 grid, (a)-(d) by increasing height, each pair in its own box."""
    bw, bh, lab = 2 * S + GAP + 2 * PAD, S + 2 * PAD, 0.22
    fig = plt.figure(figsize=(WIDTH, 2 * (bh + lab) + BOXGAP + EDGE))
    W, H = fig.get_size_inches()
    x_left = (WIDTH - 2 * bw - BOXGAP) / 2
    for n, e in enumerate(entries):
        i, j = divmod(n, 2)
        x0 = x_left + j * (bw + BOXGAP)
        y0 = (1 - i) * (bh + lab + BOXGAP) + lab
        rounded_box(fig, x0, y0, bw, bh)
        draw_pair(fig, x0 + PAD, y0 + PAD, S, *data[e], view_nm)
        fig.text((x0 + bw / 2) / W, (y0 - 0.04) / H, f'({"abcd"[n]})', ha='center', va='top')
    return fig


def save(fig, name):
    for ext in ('pdf', 'svg', 'png'):
        fig.savefig(os.path.join(OUT, f'{name}.{ext}'), dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    VIEW_NM = 3             # central 3 nm shown, as in the paper; the descriptor is always from the whole 4 nm crop
    data = load()
    save(simulation_subplots(data, VIEW_NM), 'library_simulations')
    save(experimental_subplots(data, VIEW_NM), 'SI_library_exp_grid')
