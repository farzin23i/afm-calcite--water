"""Stability of the contrast families, main families, and the LaTeX tables tab:families and tab:si-families.

Overlap     : J(F, G) = |F and G| / |F or G| in crops (Equation eq:overlap). A family is stable in a shifted
              window when its best overlap with the families of that window is at least 0.8.
Stable span : the run of lower edges around the lower edge of the family range in which the family stays stable.
Plateau     : the stable span shared by the two largest families.
Types       : robust (span covers the plateau, size above the largest size gap among the robust families),
              small robust (robust, below the gap), continuum (not robust, at least 10 % of the crops),
              unstable (the rest). Main families = robust + continuum, shown in the main text.

Run from the root folder after families.py: python family_tables.py
Inputs : Dataframes/families_30-50.csv, Dataframes/consensus_cache/
Outputs: Dataframes/family_spans.csv, tables/family_tables.tex
"""
import os, numpy as np, pandas as pd
from datapath import DATAPATH            # kept for consistency with the other scripts; no files read from it here

DF = 'Dataframes/'
RANGE = (30, 50)                                     # as in families.py
WIDTH, LOS = 20, np.arange(15, 45 + 1e-9, 2.5)       # as in families.py
STABLE, BIG = 0.8, 10.0                              # overlap mark; continuum share (% of crops)
DS = {'cal23': 1, 'Cypher1': 2, 'JP': 3}             # dataset IDs of the paper

cr = pd.read_csv(DF + f'families_{RANGE[0]}-{RANGE[1]}.csv'); fam = cr.family.to_numpy(); K = fam.max()

def best(a, b):
    return np.array([max(((a == k) & (b == c)).sum() / ((a == k) | (b == c)).sum() for c in np.unique(b[a == k]))
                     for k in range(1, K + 1)])

ov = pd.DataFrame({lo: best(fam, np.load(DF + f'consensus_cache/{lo:g}-{lo + WIDTH:g}.npy')) for lo in LOS},
                  index=range(1, K + 1))
i0 = list(LOS).index(RANGE[0])
def span(row):
    ok = row.to_numpy() >= STABLE; a = b = i0
    while a > 0 and ok[a - 1]: a -= 1
    while b < len(ok) - 1 and ok[b + 1]: b += 1
    return LOS[a], LOS[b]

g = cr.groupby('family')
tab = pd.DataFrame({'crops': g.size(), 'reps': g.level1.nunique(), 'frames': g.uid.nunique(),
                    'sessions': g.session.nunique()})
tab['share'] = 100 * tab.crops / len(cr)
comp = pd.crosstab(cr.family, cr.Dataset.map(DS), normalize='index') * 100
tab['datasets'] = [', '.join(f'{d} ({comp.loc[k, d]:.0f})' for d in comp.columns[np.argsort(-comp.loc[k].to_numpy())]
                             if comp.loc[k, d] >= 5) for k in tab.index]
tab[['lo_min', 'lo_max']] = [span(ov.loc[k]) for k in tab.index]
plateau = (max(tab.lo_min[1], tab.lo_min[2]), min(tab.lo_max[1], tab.lo_max[2]))
tab['robust'] = (tab.lo_min <= plateau[0]) & (tab.lo_max >= plateau[1])
rs = tab.crops[tab.robust].sort_values(ascending=False).to_numpy()
cut = int(np.argmax(rs[:-1] / rs[1:]))                # largest size ratio between consecutive robust families
tab['small'] = tab.robust & (tab.crops < rs[cut])
tab['type'] = np.where(tab.robust, np.where(tab.small, 'small robust', 'robust'),
                       np.where(tab.share >= BIG, 'continuum', 'unstable'))
tab['shown'] = tab.type.isin(['robust', 'continuum'])

print(f'plateau: lower edges {plateau[0]:g}-{plateau[1]:g} deg; size gap {rs[cut]} -> {rs[cut + 1]} crops')
print(f'{K} families; main families {list(tab.index[tab.shown])}, {tab.share[tab.shown].sum():.1f} % of crops')
print(tab.type.value_counts().to_string())
pd.concat([tab, ov.add_prefix('ov_')], axis=1).to_csv(DF + 'family_spans.csv')

def rows(t, bold):
    out = []
    for k, r in t.iterrows():
        sp = f'\\num{{{r.lo_min:g}}}' if r.lo_min == r.lo_max else f'\\num{{{r.lo_min:g}}}--\\num{{{r.lo_max:g}}}'
        b = bold and r.type == 'robust'
        name, kind = (f'\\textbf{{F{k}}}', f'\\textbf{{{r.type}}}') if b else (f'F{k}', r.type)
        out.append(f'{name} & \\num{{{r.crops}}} & {r.share:.1f} & {r.reps} & {r.frames} & {r.sessions} & '
                   f'{r.datasets} & {sp} & {kind} \\\\')
    return '\n'.join(out)

head = ('\\begin{tabular}{lrrrrrlll}\n\\hline\nFamily & $N_c$ & Share (\\%) & $N_r$ & $N_f$ & $N_s$ & Datasets (\\%) & '
        'Stable lower edges (\\unit{\\degree}) & Type \\\\\n\\hline\n')
os.makedirs('tables', exist_ok=True)
with open('tables/family_tables.tex', 'w') as f:
    f.write('% tab:families (main families)\n' + head + rows(tab[tab.shown], False) + '\n\\hline\n\\end{tabular}\n\n')
    f.write('% tab:si-families (all families, robust in bold)\n' + head + rows(tab, True) + '\n\\hline\n\\end{tabular}\n')
print('written tables/family_tables.tex')
