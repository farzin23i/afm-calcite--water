from datapath import DATAPATH

import numpy as np, pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

full_addresses= np.load('full_addresses.npy')

yy, xx = np.indices((128, 128)); r = np.hypot(yy-64, xx-64)
BAND = r < 56

def gini(x):
    x = np.sort(x.ravel())
    n = x.size
    i = np.arange(1, n + 1)
    return 2 * np.sum(i * x) / (n * np.sum(x) + 1e-12) - (n + 1) / n


def score_gini(path):
    try:
        desc= np.load(DATAPATH+path)[BAND]
        concentration= gini(desc ** 2)
        return (path, concentration)
    except Exception:
        return (path, np.nan)

results = Parallel(n_jobs=-1, batch_size=64)(
    delayed(score_gini)(p) for p in tqdm(full_addresses)
)

df_gini= pd.DataFrame(columns=['address', 'gini'], data=results)
df_gini.to_csv(f'Dataframes/df_GATE_gini.csv', index=False)
