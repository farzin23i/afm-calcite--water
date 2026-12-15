from datapath import DATAPATH

import numpy as np, pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm
from roundness import elongation

yy, xx = np.indices((128,128)); r = np.hypot(yy-64, xx-64)
BAND = (r > 10) & (r < 56)

df     = pd.read_csv(f'Dataframes/df_GATE_gini.csv')
passed = df[df.gini >= 0.870].copy()

def one(a):
    try:    return (a, *elongation(np.load(DATAPATH+a), BAND))
    except Exception as e: return (a, np.nan, np.nan, np.nan)

res = Parallel(n_jobs=-1, batch_size=64)(delayed(one)(a) for a in tqdm(passed.address))
e   = pd.DataFrame(res, columns=["address", "n", "amean", "amax"])
passed = passed.merge(e, on="address")
passed.to_csv(f'Dataframes/df_GATE_elong.csv', index=False)
print(passed[["n","amean","amax"]].describe().round(3))

