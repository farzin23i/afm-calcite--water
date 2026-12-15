"""Galleries of the contrast families, in the style of the library gallery.

Main figure : the families marked shown in Dataframes/family_spans.csv (robust families above the size gap, plus
              the continuum family), two columns, family colours.
SI figure   : all other families, three columns, grey.
Each cell   : unit-length amplitudes of the family mean (filled bars, y axis 0 to 1 as in the library
              gallery); thin lines give the 25th to 75th percentile over the family's representatives,
              each in the mirror orientation closest to the mean; beside it the registered crop
              (central 3 nm, empty registration corners white, magma) of the member crop closest to the
              family mean, and the family mean drawn as blobs at the nine site positions with their Friedel
              partners (blobs_from_coo, viridis, each cell scaled to its strongest site, full 128 px grid).
              Site positions come from registration.py (FP_HK on the reference lattice B_REF, rounded to the
              nearest pixel, as in the fingerprint step). One 1 nm scale bar on the first crop tile.
Inputs      : Dataframes/df_fp_FP01.csv, families_30-50.csv, family_spans.csv; registered crops under DATAPATH
              (address DESCRPT_v-... -> CROPSreg_v-...); registration.py and datapath.py in the root folder
Usage       : run from the root folder
              python FigCodes/gallery_families.py list -> Dataframes/gallery_families_closest.csv (3 candidates per
                                                          family, closest to the mean, one per frame)
              python FigCodes/gallery_families.py      -> figures/gallery_families.*, figures/SI_gallery_families.*
              PICK = {family: 2} uses the second candidate where the first does not print well.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # root folder
import numpy as np, pandas as pd
import matplotlib as mpl, matplotlib.pyplot as plt
from skimage.filters import gaussian
from registration import FP_HK, B_REF, SIZE
from datapath import DATAPATH

DF = 'Dataframes/'
OUT = 'figures/'
LABELS, TABLE = 'families_30-50.csv', 'family_spans.csv'
N_CAND = 3                              # candidates per family
PICK = {2:3, 4:2, 5:2}                               # e.g. {4: 2}
PX_NM, SHOW_NM, BAR_NM = 51.2, 3.0, 1.0 # 512 px per 10 nm; displayed size; scale bar
FP = [f'fp{i}' for i in range(1, 10)]
MIR = [0, 1, 3, 2, 4, 6, 5, 7, 8]
HUE = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#4a3aa7', '#a23b3b']
GREY = '#7a7a7a'

source_im = lambda adr: adr.replace('DESCRPT', 'CROPS')
crop_file = lambda adr: os.path.join(DATAPATH, source_im(adr.replace('DESCRPT_', 'DESCRPTreg_')))

mpl.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'Times New Roman'],
                     'mathtext.fontset': 'stix', 'font.size': 7, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'svg.fonttype': 'none'})

def unit(X): return X / np.linalg.norm(X, axis=-1, keepdims=True)

def c1(A, B):
    U, V = unit(A**2), unit(B**2)
    return np.degrees(np.arccos(np.clip(np.maximum(U @ V.T, U @ V[:, MIR].T), -1, 1)))

def oriented(X, ref):
    """Rows of X in the mirror orientation closest to ref (angle on squared amplitudes)."""
    flip = unit(X[:, MIR]**2) @ unit(ref**2) > unit(X**2) @ unit(ref**2)
    return np.where(flip[:, None], X[:, MIR], X)

def group_mean(X): return unit(oriented(X, X[0]).mean(0))

def centre(img):
    n = int(round(SHOW_NM * PX_NM)); i = (img.shape[0] - n) // 2
    return img[i:i + n, i:i + n]

def show_crop(ax, img, scalebar=False):
    img = centre(np.asarray(img, float)).copy(); img[img == 0] = np.nan
    lo, hi = np.nanpercentile(img, [1, 99])
    cm = plt.get_cmap('magma').copy(); cm.set_bad('white')
    ax.imshow(img, cmap=cm, vmin=lo, vmax=hi, origin='lower', interpolation='nearest')
    if scalebar:
        n = img.shape[0]; L = BAR_NM * PX_NM; x0, y0 = 0.08 * n, 0.08 * n
        ax.plot([x0, x0 + L], [y0, y0], color='white', lw=1.5, solid_capstyle='butt')
        ax.text(x0 + L / 2, y0 + 0.05 * n, f'{BAR_NM:g} nm', color='white', fontsize=5.5, ha='center', va='bottom')

def site_pixels():
    """(row, col) of the nine fingerprint sites on the descriptor grid, in fingerprint order."""
    return np.rint(SIZE // 2 + FP_HK @ B_REF.T).astype(int)

def blobs_from_coo(sites, values=1):
    N = SIZE
    SIGMA = 2.0
    sten = np.zeros((N, N), dtype=np.float32)
    sten[sites[:, 0], sites[:, 1]] = values
    sten[(-sites[:, 0]) % N, (-sites[:, 1]) % N] = values   # Friedel partner
    return sten, gaussian(sten, sigma=SIGMA)

def show_fp(ax, fp, sites):
    ax.imshow(blobs_from_coo(sites, fp)[1], cmap='viridis', vmin=0, origin='lower', interpolation='nearest')

def load():
    fp = pd.read_csv(os.path.join(DF, 'df_fp_FP01.csv'))
    df = fp.merge(pd.read_csv(os.path.join(DF, LABELS))[['address', 'level1', 'family']], on='address')
    return df, unit(df[FP].to_numpy())

def candidates(df, X, fams):
    rows = []
    for k in fams:
        idx = np.where(df.family == k)[0]; m = group_mean(X[idx]); d = c1(X[idx], m[None])[:, 0]; seen = set()
        for i in idx[np.argsort(d)]:
            if df.uid.iloc[i] in seen: continue
            seen.add(df.uid.iloc[i])
            rows.append(dict(family=k, rank=len(seen), d=round(c1(X[[i]], m[None])[0, 0], 2), uid=df.uid.iloc[i],
                             crop=os.path.basename(df.address.iloc[i]), address=df.address.iloc[i]))
            if len(seen) == N_CAND: break
    return pd.DataFrame(rows)

def entry(k, df, X, cand):
    idx = np.where(df.family == k)[0]; m = group_mean(X[idx])
    reps = df.level1.iloc[idx].to_numpy()
    R = np.vstack([group_mean(X[idx[reps == r]]) for r in np.unique(reps)])
    q = np.percentile(oriented(R, m), [25, 75], axis=0)
    c = cand[(cand.family == k) & (cand['rank'] == PICK.get(k, 1))].iloc[0]
    return dict(k=k, mean=m, q=q, nc=len(idx), nf=df.uid.iloc[idx].nunique(), crop=c.address)

def panel(fig, box, e, colour, W, H, scalebar):
    """One cell: bars, crop, fingerprint blobs side by side in one row (layout of the library gallery)."""
    x0, y0, w, h = box
    side = h * H / W; gap = 0.04 * w; bw = w - 2 * side - 2 * gap
    ax = fig.add_axes([x0, y0, bw, h]); s = np.arange(1, 10)
    ax.vlines(s, e['q'][0], e['q'][1], color='black', lw=0.6, zorder=3)
    ax.bar(s, e['mean'], 0.6, color=colour, lw=0)
    ax.set_xlim(0.4, 9.6); ax.set_ylim(0, 1.0); ax.set_xticks([1, 5, 9]); ax.set_yticks([0, 0.5, 1.0])
    ax.tick_params(length=2, pad=1.5, labelsize=6)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    nf = f"{e['nf']} frame{'s' if e['nf'] > 1 else ''}"
    fig.text(x0, y0 + h + 0.06 / H, f"F{e['k']}  ·  {e['nc']:,} crops, {nf}", fontsize=6.5, va='bottom')
    a1 = fig.add_axes([x0 + bw + gap, y0, side, h])
    show_crop(a1, np.load(crop_file(e['crop']), allow_pickle=False), scalebar)
    a2 = fig.add_axes([x0 + bw + 2 * gap + side, y0, side, h])
    show_fp(a2, e['mean'], SITES_ARR)
    for a in (a1, a2):
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values(): sp.set_linewidth(0.5)
    return ax

def figure(entries, colours, ncol, name):
    W = 5.2; TOP, TITLE, AX, XLAB = 0.06, 0.18, 0.62 if ncol == 2 else 0.42, 0.18   # inches
    rows = int(np.ceil(len(entries) / ncol)); H = TOP + rows * (TITLE + AX + XLAB)
    fig = plt.figure(figsize=(W, H))
    lm, rm, cg = 0.055, 0.005, 0.04; cw = (1 - lm - rm - cg * (ncol - 1)) / ncol
    for n, (e, col) in enumerate(zip(entries, colours)):
        r, c = divmod(n, ncol); y = H - TOP - (r + 1) * (TITLE + AX + XLAB) + XLAB
        ax = panel(fig, (lm + c * (cw + cg), y / H, cw, AX / H), e, col, W, H, scalebar=(n == 0))
        if c == 0: ax.set_ylabel('normalised amplitude', fontsize=6, labelpad=2)
    os.makedirs(OUT, exist_ok=True)
    for ext in ('pdf', 'svg', 'png'): fig.savefig(os.path.join(OUT, f'{name}.{ext}'), dpi=300)
    plt.close(fig)

if __name__ == '__main__':
    SITES_ARR = site_pixels()
    df, X = load()
    tab = pd.read_csv(os.path.join(DF, TABLE), index_col=0)
    main = sorted(tab.index[tab.shown]); rest = sorted(tab.index[~tab.shown])
    cand = candidates(df, X, sorted(tab.index))
    if len(sys.argv) > 1 and sys.argv[1] == 'list':
        cand.to_csv(os.path.join(DF, 'gallery_families_closest.csv'), index=False); sys.exit()
    figure([entry(k, df, X, cand) for k in main], HUE, 2, 'gallery_families')
    figure([entry(k, df, X, cand) for k in rest], [GREY] * len(rest), 3, 'SI_gallery_families')
