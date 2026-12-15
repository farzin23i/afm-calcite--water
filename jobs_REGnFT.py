### 'prod-01': registration.py (lattice-constant reference, gate detector,
  #            desc**2 weights). Every fittable crop is registered and saved;
  #            tests 1 and 2 are logged (test1, test2), the cut is applied from the log.
  #
  # Usage:  python jobs_REGnFT.py        all crops of df_gated.csv
  #         python jobs_REGnFT.py 3      first 3 crops only, to '<ver_out>_test'
  #
  # Outputs (DATAPATH):
  #   DESCRPTreg_v-<ver>/<name>.npy   recomputed descriptor of the registered crop
  #   CROPSreg_v-<ver>/<name>.npy     registered real-space crop
  #   regLog_<ver>.csv                one row per input crop (appended per chunk)
  #   regPeaks_<ver>/chunk_###.npz    detected peaks (dy, dx, amp), for scan-level fits
  #   regParams_<ver>.json            all constants of the run

from datapath import DATAPATH

import os
import sys
import json
import shutil
import numpy as np
import pandas as pd
from pathlib import Path
from joblib import Parallel, delayed
from scipy.signal import windows
from skimage.filters import gaussian

import roundness
import registration as rg


ver_out = 'prod-01'
GATED = 'Dataframes/df_gated.csv'
source_im= lambda adr:adr.replace('DESCRPT', 'CROPS')

N_JOBS = int(os.environ.get('SLURM_CPUS_PER_TASK', os.cpu_count()))
CHUNK = 500

radis = 64
padded_size = 512
centr = padded_size // 2
SMOOTH_SIGMA = 0.1


def smooth_bandpass_mask(low_cut, high_cut, order=3):
    """Butterworth band pass on the (2*radis)^2 descriptor grid."""
    y, x = np.ogrid[:2 * radis, :2 * radis]
    dist = np.hypot(x - radis, y - radis)
    dist[radis, radis] = 1e-5
    return 1 / (1 + (low_cut / dist) ** (2 * order)) / (1 + (dist / high_cut) ** (2 * order))

mask = smooth_bandpass_mask(rg.BAND[0], rg.BAND[1])


def normalize1(inp):
    out = inp - np.min(inp)
    return out / np.max(out)


def descriptor(crop, mask=mask, padded=padded_size, radis=radis):
    """Fourier descriptor: Blackman window, zero padding, central (2*radis)^2, band pass."""
    sy, sx = crop.shape
    window = np.outer(windows.blackman(sy), windows.blackman(sx))
    ft = np.fft.fft2(window * normalize1(crop), s=(padded, padded), norm='ortho')
    c = padded // 2
    return np.fft.fftshift(np.abs(ft))[c - radis:c + radis, c - radis:c + radis] * mask


def process(address, path, path_arr):
    """Register one crop. path, path_arr: output folders (passed in, because
    joblib workers do not run the __main__ block). Returns (log row, peaks array (N_PEAKS, 3) padded with NaN)."""
    row = dict(address=address)
    peaks = np.full((roundness.N_PEAKS, 3), np.nan)
    try:
        r = rg.register(np.load(DATAPATH+address))
        # r = rg.register(np.load(address))
        n = len(r['V'])
        peaks[:n, :2], peaks[:n, 2] = r['V'], r['amp']
        row['n_peaks'] = n
        if r['T'] is not None:
            crop_reg = rg.warp_realspace(normalize1(np.load(DATAPATH+source_im(address))), r['T'])
            # crop_reg = rg.warp_realspace(normalize1(np.load(source_im(address))), r['T'])
            desc_reg = descriptor(crop_reg)
            on_site = rg.on_site_power(desc_reg)
            name = Path(address).stem
            np.save(path + name, desc_reg)
            np.save(path_arr + name, crop_reg)
            (a_dy, b_dy), (a_dx, b_dx) = r['cell']
            row.update({k: r[k] for k in ('rot', 'sa', 'sb', 'shear', 'strain', 'site_shift')},
                       a_dy=a_dy, a_dx=a_dx, b_dy=b_dy, b_dx=b_dx,
                       on_site=on_site,
                       test1=r['ok'], test2=on_site >= rg.ON_SITE_MIN)
    except Exception as e:
        row['error'] = f'{type(e).__name__}: {e}'
    return row, peaks


def fresh_dir(p):
    if os.path.exists(p):
        shutil.rmtree(p)
    os.makedirs(p)

if __name__ == '__main__':
    gated = pd.read_csv(GATED)
    n_test = int(sys.argv[1]) if len(sys.argv) > 1 else None
    if n_test:
        gated, ver_out = gated.head(n_test), ver_out + '_test'
    addresses = gated['address'].tolist()
    
    path = DATAPATH + f'DESCRPTreg_v-{ver_out}/'
    path_arr = DATAPATH + f'CROPSreg_v-{ver_out}/'
    path_pk = DATAPATH  + f'regv{ver_out}/regPeaks_{ver_out}/'
    log_file = DATAPATH + f'regv{ver_out}/regLog_{ver_out}.csv'
    for p in (path, path_arr, path_pk):
        fresh_dir(p)
    if os.path.exists(log_file):
        os.remove(log_file)
    
    params = dict(A_NM=rg.A_NM, B_NM=rg.B_NM, GRID=rg.GRID, BAND=rg.BAND,
                  A_STAR=rg.A_STAR, B_STAR=rg.B_STAR, ROT_STEP=rg.ROT_STEP,
                  SITE_TOL=rg.SITE_TOL, ON_SITE_MIN=rg.ON_SITE_MIN, FP_HK=rg.FP_HK.tolist(), peak_weight='amp**2',
                  K_SIGMA=roundness.K_SIGMA, MIN_DISTANCE=roundness.MIN_DISTANCE,
                  N_PEAKS=roundness.N_PEAKS, padded_size=padded_size,
                  smooth_sigma=SMOOTH_SIGMA, input=GATED, n_crops=len(addresses))
    with open(DATAPATH + f'regv{ver_out}/regParams_{ver_out}.json', 'w') as f:
        json.dump(params, f, indent=1)
    
    meta = gated.set_index('address')[['Dataset', 'session', 'uid']]
    for k, start in enumerate(range(0, len(addresses), CHUNK)):
        chunk = addresses[start:start + CHUNK]
        out = Parallel(n_jobs=N_JOBS)(delayed(process)(a, path, path_arr) for a in chunk)
        rows = pd.DataFrame([o[0] for o in out]).join(meta, on='address')
        rows.to_csv(log_file, mode='a', header=(k == 0), index=False)
        np.savez(path_pk + f'chunk_{k:03d}.npz', address=np.array(chunk),
                 peaks=np.stack([o[1] for o in out]))
        print(f'{start + len(chunk)} / {len(addresses)}', flush=True)
    

    log = pd.read_csv(log_file)
    assert len(log) == len(addresses), (len(log), len(addresses))
    print('errors:', log['error'].notna().sum() if 'error' in log else 0)

    log['registered'] = log.test1.fillna(False).astype(bool) & log.test2.fillna(False).astype(bool)
    log.to_csv(log_file, index=False)

    reg = log.loc[log.registered, ['address', 'uid', 'session', 'Dataset',
                                   'rot', 'sa', 'sb', 'shear']].copy()
    # name = reg.address.map(lambda a: Path(a).name)
    # reg['desc_reg'] = path + name
    # reg['crop_reg'] = path_arr + name
    reg.to_csv(f'Dataframes/df_registered_{ver_out}.csv', index=False)

    print(log.groupby('Dataset').registered.agg(['sum', 'size']))
    print('Done!')
