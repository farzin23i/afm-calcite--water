"""
Fingerprints of all registered crops.

Reads df_registered_<REG_VER>.csv, keeps the registered crops, computes the
nine-site fingerprint of each desc_reg and writes df_fp_<VER>.csv: the input
columns plus fp1 ... fp9 (paper site numbers).
"""
from datapath import DATAPATH

import os
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from fingerprint import fingerprint

REG_VER = 'prod-01'
VER = 'FP01'
IN_CSV = f'Dataframes/df_registered_{REG_VER}.csv'
OUT_DIR = 'Dataframes'
COLS = [f'fp{i}' for i in range(1, 10)]


def one(addr):
    return fingerprint(np.load(addr))


if __name__ == '__main__':

    df = pd.read_csv(IN_CSV)
    fps = Parallel(n_jobs=-1)(delayed(one)(os.path.join(DATAPATH, a.replace('DESCRPT_', 'DESCRPTreg_'))) for a in df.address)
    df[COLS] = np.array(fps)

    df.to_csv(f'{OUT_DIR}/df_fp_{VER}.csv', index=False)
    print(f'{len(df)} crops, {df[COLS].isna().any(axis=1).sum()} without any site')
    print('Done!')