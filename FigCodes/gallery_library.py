"""Gallery: library entries against their nearest crop representatives.

Main figure : explicit tip models (rows CO3, Ca, OH; columns L1, L2) and a separate STA row.
SI figure   : the four experimental library images (Exp L1 to L4), same layout.
Each panel  : unit-length amplitudes of the model (open bars) and of its nearest representative (filled bars),
              the representative shown in the mirror orientation closest to the model; thin lines give the
              range over all representatives within L; beside it the library image and a member crop of the
              nearest representative, central 3 nm, empty registration corners white. One 1 nm scale bar on
              the first image tile of each figure (all tiles share the scale).
Inputs      : Dataframes/df_fp_FP01.csv, df_fp_sim_FP01.csv, level1_T1.csv (representative labels),
              simDesc_Crops_02.npz; registered crops under DATAPATH (address DESCRPT_v-... -> CROPSreg_v-...)
Usage       : run from the root folder
              python FigCodes/gallery_library.py list -> Dataframes/gallery_library_closest.csv (3 candidate crops
                                                         per entry, closest to the representative mean, one per frame)
              python FigCodes/gallery_library.py      -> figures/gallery_library.*, figures/SI_gallery_exp.*
              PICK = {'CaTip_F1': 2} uses the second candidate where the first does not print well.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # root folder
import numpy as np, pandas as pd
import matplotlib as mpl, matplotlib.pyplot as plt
from datapath import DATAPATH

DF = 'Dataframes/'
OUT = 'figures/'
SIMFILE = 'simDesc_Crops_02.npz'
LABELS = 'level1_T1.csv'
L = 8.5                                 # closest pair of explicit tip models (deg)
PX_NM = 51.2                            # 512 px per 10 nm
SHOW_NM = 3.0
FP = [f'fp{i}' for i in range(1, 10)]
MIR = [0, 1, 3, 2, 4, 6, 5, 7, 8]
FILL, EDGE = '#7a7a7a', 'black'
N_CAND, BAR_NM = 3, 1.0
PICK = {'STA_F1':2, 'CO3Tip_F1':2,'CaTip_F1':2, 'Exp1_L2':2}                               # e.g. {'CaTip_F1': 2}

source_im = lambda adr: adr.replace('DESCRPT', 'CROPS')
crop_file = lambda adr: os.path.join(DATAPATH, source_im(adr.replace('DESCRPT_', 'DESCRPTreg_')))

mpl.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'Times New Roman'],
                     'mathtext.fontset': 'stix', 'font.size': 7, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'svg.fonttype': 'none'})

NAME = {'CO3Tip': r'CO$_3$ tip', 'CaTip': 'Ca tip', 'OHTip': 'OH tip', 'STA': 'STA', 'Exp1': 'Exp.'}

def unit(X): return X / np.linalg.norm(X, axis=-1, keepdims=True)

def c1(A, B):
    U, V = unit(A**2), unit(B**2)
    return np.degrees(np.arccos(np.clip(np.maximum(U @ V.T, U @ V[:, MIR].T), -1, 1)))

def oriented(x, ref):
    """x in the mirror orientation closest to ref (angle on squared amplitudes)."""
    return x[MIR] if unit(x[MIR]**2) @ unit(ref**2) > unit(x**2) @ unit(ref**2) else x

def group_mean(X):
    flip = unit(X[:, MIR]**2) @ unit(X[0]**2) > unit(X**2) @ unit(X[0]**2)
    return unit(np.where(flip[:, None], X[:, MIR], X).mean(0))

def centre(img):
    n = int(round(SHOW_NM * PX_NM)); i = (img.shape[0] - n) // 2
    return img[i:i + n, i:i + n]

def show(ax, img, empty_white=False, scalebar=False):
    img = centre(np.asarray(img, float)).copy()
    if empty_white: img[img == 0] = np.nan
    lo, hi = np.nanpercentile(img, [1, 99])
    cm = plt.get_cmap('magma').copy(); cm.set_bad('white')
    ax.imshow(img, cmap=cm, vmin=lo, vmax=hi, origin='lower', interpolation='nearest')
    if scalebar:
        n = img.shape[0]; L_px = BAR_NM * PX_NM; x0, y0 = 0.08 * n, 0.08 * n
        ax.plot([x0, x0 + L_px], [y0, y0], color='white', lw=1.5, solid_capstyle='butt')
        ax.text(x0 + L_px / 2, y0 + 0.05 * n, f'{BAR_NM:g} nm', color='white', fontsize=5.5, ha='center', va='bottom')
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_linewidth(0.5)

def label(tip):
    base, f = tip.rsplit('_', 1)
    return f'{NAME[base]} {f.replace("F", "L")}'

def load():
    df = pd.read_csv(os.path.join(DF, 'df_fp_FP01.csv')).merge(
        pd.read_csv(os.path.join(DF, LABELS))[['address', 'level1']], on='address')
    lab = df.level1.to_numpy()
    lib = pd.read_csv(os.path.join(DF, 'df_fp_sim_FP01.csv'))
    sims = np.load(os.path.join(DATAPATH, SIMFILE), allow_pickle=False)['crop']   # order as df_fp_sim_FP01.csv
    X = unit(df[FP].to_numpy()); keys = np.unique(lab)
    R = np.vstack([group_mean(X[lab == k]) for k in keys])
    return df, lab, lib, sims, X, keys, R

def entry(i, df, lab, lib, X, keys, R):
    m = unit(lib[FP].to_numpy()[i]); d = c1(m[None], R)[0]; j = d.argmin(); k = keys[j]
    idx = np.where(lab == k)[0]
    cand, seen = [], set()                                    # closest crops to the representative mean, one per frame
    for c in idx[np.argsort(c1(X[idx], R[[j]])[:, 0])]:
        if df.uid.iloc[c] in seen: continue
        seen.add(df.uid.iloc[c]); cand.append(df.address.iloc[c])
        if len(cand) == N_CAND: break
    tip = lib.tip.iloc[i]
    within = np.where(d < L)[0]
    rng = np.array([oriented(R[w], m) for w in within]) if len(within) else None
    return dict(tip=tip, model=m, rep=oriented(R[j], m), d=d[j], nc=len(idx),
                nf=df.uid.iloc[idx].nunique(), rng=rng, n_within=len(within),
                cand=cand, crop=cand[min(PICK.get(tip, 1), len(cand)) - 1])

def panel(fig, box, e, sim, W, H, scalebar=False):
    """One cell: bars, simulated image, crop, side by side in one row."""
    x0, y0, w, h = box                                      # figure fractions
    side = h * H / W                                         # square image width in figure fraction
    gap = 0.04 * w
    bw = w - 2 * side - 2 * gap
    ax = fig.add_axes([x0, y0, bw, h])
    s = np.arange(1, 10)
    if e['rng'] is not None:
        ax.vlines(s + 0.2, e['rng'].min(0), e['rng'].max(0), color='black', lw=0.6)
    ax.bar(s + 0.2, e['rep'], 0.4, color=FILL, lw=0)
    ax.bar(s - 0.2, e['model'], 0.4, facecolor='none', edgecolor=EDGE, lw=0.6)
    ax.set_xlim(0.4, 9.6); ax.set_ylim(0, 1.0); ax.set_xticks([1, 5, 9]); ax.set_yticks([0, 0.5, 1.0])
    ax.tick_params(length=2, pad=1.5, labelsize=6)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    match = e['d'] < L
    nf = f"{e['nf']} frame{'s' if e['nf'] > 1 else ''}"
    fig.text(x0, y0 + h + 0.06 / H, f"{label(e['tip'])}  ·  $d$ = {e['d']:.1f}°  ·  {e['nc']} crops, {nf}",
             fontsize=6.5, fontweight='bold' if match else 'normal', color='black' if match else '0.35', va='bottom')
    a1 = fig.add_axes([x0 + bw + gap, y0, side, h]); show(a1, sim, scalebar=scalebar)
    a2 = fig.add_axes([x0 + bw + 2 * gap + side, y0, side, h])
    show(a2, np.load(crop_file(e['crop']), allow_pickle=False), empty_white=True)
    top = 'lib.' if e['tip'].startswith('Exp') else 'sim.'
    for a, t in ((a1, top), (a2, 'exp.')):
        a.text(0.04, 0.96, t, transform=a.transAxes, color='white', fontsize=5.5, va='top')
    return ax

def figure(entries, sims, rows, name, sep_after=None, height=None):
    """rows: list of lists of library indices (None = empty slot)."""
    ncol = max(len(r) for r in rows); W = 5.2
    TOP, TITLE, AX, XLAB, SEP = 0.30, 0.18, 0.62, 0.18, 0.14       # inches
    H = height or (TOP + len(rows) * (TITLE + AX + XLAB) + (SEP if sep_after is not None else 0))
    fig = plt.figure(figsize=(W, H))
    lm, rm, cg = 0.055, 0.005, 0.04; cw = (1 - lm - rm - cg * (ncol - 1)) / ncol
    y = H - TOP; first = True
    for r, row in enumerate(rows):
        if sep_after is not None and r == sep_after + 1:
            fig.add_artist(plt.Line2D([lm, 1 - rm], [(y - SEP / 2 + 0.04) / H] * 2, color='0.6', lw=0.6, ls='--'))
            y -= SEP
        y -= TITLE + AX
        for c, i in enumerate(row):
            if i is None: continue
            ax = panel(fig, (lm + c * (cw + cg), y / H, cw, AX / H), entries[i], sims[i], W, H, scalebar=first)
            first = False
            if c == 0: ax.set_ylabel('normalised amplitude', fontsize=6, labelpad=2)
        y -= XLAB
    h = [plt.Rectangle((0, 0), 1, 1, facecolor='none', edgecolor=EDGE, lw=0.6),
         plt.Rectangle((0, 0), 1, 1, color=FILL), plt.Line2D([], [], color='black', lw=0.6)]
    fig.legend(h, ['simulation', 'nearest representative', f'range within $L$'], loc='upper center',
               ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 1.005), handlelength=1.4)
    os.makedirs(OUT, exist_ok=True)
    for ext in ('pdf', 'svg', 'png'): fig.savefig(os.path.join(OUT, f'{name}.{ext}'), dpi=300)
    plt.close(fig)

if __name__ == '__main__':
    df, lab, lib, sims, X, keys, R = load()
    E = [entry(i, df, lab, lib, X, keys, R) for i in range(len(lib))]
    if len(sys.argv) > 1 and sys.argv[1] == 'list':
        pd.DataFrame([dict(tip=e['tip'], rank=r + 1, crop=os.path.basename(c), address=c)
                      for e in E for r, c in enumerate(e['cand'])]) \
          .to_csv(os.path.join(DF, 'gallery_library_closest.csv'), index=False); sys.exit()
    for e in E: print(f"{e['tip']:10s} d {e['d']:5.1f}  Nc {e['nc']:3d}  Nf {e['nf']:2d}  within L {e['n_within']:2d}  {e['crop']}")
    ix = {t: i for i, t in enumerate(lib.tip)}
    figure(E, sims, [[ix['CO3Tip_F1'], ix['CO3Tip_F2']],
                     [ix['CaTip_F1'], ix['CaTip_F2']],
                     [ix['OHTip_F1'], ix['OHTip_F2']],
                     [ix['STA_F1'], ix['STA_F2']]], 'gallery_library', sep_after=2)
    figure(E, sims, [[ix['Exp1_L1'], ix['Exp1_L2']], [ix['Exp1_L3'], ix['Exp1_L4']]], 'SI_gallery_exp')
