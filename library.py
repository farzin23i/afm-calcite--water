"""Distances between the entries of the reference library (Figure fig:sim2sim).

L, the resolution of the explicit tip library, is the smallest distance between two explicit tip models
(CO3, Ca, OH; STA and Exp excluded); representatives.py reads it from the output table.

Run from the root folder: python library.py
Inputs : Dataframes/df_fp_sim_FP01.csv
Outputs: Dataframes/library_distances_C1.csv (entries named 'CO3 L1', 'Ca L2', 'STA L1', 'Exp L3', ...)
"""
import numpy as np, pandas as pd
from datapath import DATAPATH            # kept for consistency with the other scripts; no files read from it here
from distance import FP, unit, c1

DF = 'Dataframes/'

lib = pd.read_csv(DF + 'df_fp_sim_FP01.csv')
name = (lib.tip.str.replace('Tip_F', ' L', regex=False).str.replace('_F', ' L', regex=False)
        .str.replace(r'^Exp\d*_L', 'Exp L', regex=True))
D = pd.DataFrame(c1(unit(lib[FP].to_numpy())), index=name, columns=name)
D.to_csv(DF + 'library_distances_C1.csv')

tips = [n for n in name if n.split()[0] in ('CO3', 'Ca', 'OH')]
Dt = D.loc[tips, tips].where(~np.eye(len(tips), dtype=bool))
print(f'L = {Dt.min().min():.2f} deg ({Dt.min().idxmin()} vs {Dt[Dt.min().idxmin()].idxmin()})')
