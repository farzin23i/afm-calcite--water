### 'prod-01': crop experimental frames at fixed physical size and compute their Fourier maps.
  #
  # Usage:  python jobs_CRoPnFT.py        all frames of df_Raw_FRQ_ALL.csv
  #         python jobs_CRoPnFT.py 3      first 3 frames only, to '<ver_out>_test'
  #
  # Outputs (DATAPATH):
  #   DESCRPT_v-<ver>/<name>__NN.npy   Fourier descriptor of crop NN
  #   CROPS_v-<ver>/<name>__NN.npy     real-space crop NN (resized, not normalised)


from datapath import DATAPATH

import os
import sys
import shutil
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import windows
from skimage.transform import resize


N_JOBS = int(os.environ.get('SLURM_CPUS_PER_TASK', os.cpu_count()))
CHUNK = 500

NAME = lambda nm: '__'.join(nm.replace('/', '_').split('__')[:3])


radis = 64
padded_size = 512
L_CROP_NM = 4
PX_NM= 0.01953125
BAND = (10, 56)                  # pass band, px

STRIDE_NM= 1.25


def smooth_bandpass_mask(low_cut, high_cut, order=3):
    """Butterworth band pass on the (2*radis)^2 descriptor grid."""
    y, x = np.ogrid[:2 * radis, :2 * radis]
    dist = np.hypot(x - radis, y - radis)
    dist[radis, radis] = 1e-5
    return 1 / (1 + (low_cut / dist) ** (2 * order)) / (1 + (dist / high_cut) ** (2 * order))

mask = smooth_bandpass_mask(BAND[0], BAND[1])


def normalize1(inp):
    out = inp - np.min(inp)
    return out / np.max(out)


def scissors_xy(image, L, px_nm=PX_NM, l_crop_nm=L_CROP_NM, stride_nm=STRIDE_NM):
    """Resize a square frame of side L (nm) to px_nm per pixel, then cut crops of
    l_crop_nm every stride_nm. Returns (crops, Y, X); crops is None if the frame
    is smaller than one crop."""
    M, lpx, s = round(L / px_nm), round(l_crop_nm / px_nm), round(stride_nm / px_nm)
    if M < lpx:
        return None, 0, 0
    img = resize(image, (M, M), anti_aliasing=True, preserve_range=True)
    n = (M - lpx) // s + 1
    crops = np.stack([img[s * j:s * j + lpx, s * i:s * i + lpx]
                      for j in range(n) for i in range(n)])
    return crops, n, n


def descriptor(crop, mask=mask, padded=padded_size, radis=radis):
    """Fourier descriptor: Blackman window, zero padding, central (2*radis)^2, band pass."""
    sy, sx = crop.shape
    window = np.outer(windows.blackman(sy), windows.blackman(sx))
    ft = np.fft.fft2(window * normalize1(crop), s=(padded, padded), norm='ortho')
    c = padded // 2
    return np.fft.fftshift(np.abs(ft))[c - radis:c + radis, c - radis:c + radis] * mask


def process(fname, L, path, path_im):
    """Crop one frame and save descriptors and crops. path, path_im: output folders
    (passed in, because joblib workers do not run the __main__ block). Returns the number of crops."""
    crops, _, _ = scissors_xy(np.load(DATAPATH + fname), L)
    if crops is None:
        return 0
    for smp, crop in enumerate(crops):
        np.save(path + NAME(fname) + f'__{smp:02}', descriptor(crop))
        np.save(path_im + NAME(fname) + f'__{smp:02}', crop)
    return len(crops)


def fresh_dir(p):
    if os.path.exists(p):
        shutil.rmtree(p)
    os.makedirs(p)


if __name__ == '__main__':
    ver_out = 'prod-01'
    df_Raw = pd.read_csv("Dataframes/df_Raw_FRQ_Prod.csv")
    n_test = int(sys.argv[1]) if len(sys.argv) > 1 else None
    if n_test:
        df_Raw, ver_out = df_Raw.head(n_test), ver_out + '_test'

    path = DATAPATH + f'DESCRPT_v-{ver_out}/'
    path_im = DATAPATH + f'CROPS_v-{ver_out}/'
    for p in (path, path_im):
        fresh_dir(p)

    n = Parallel(n_jobs=N_JOBS, verbose=5)(delayed(process)(f, L, path, path_im)
                 for f, L in zip(df_Raw.file_name, df_Raw.x_range))

    skipped = df_Raw.file_name[np.array(n) == 0].tolist()
    print(f'{sum(n)} crops from {len(n) - len(skipped)} frames; {len(skipped)} frames smaller than one crop:')
    for f in skipped:
        print('  ', f)
    print('Done!')