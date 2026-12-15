# afm-calcite--water

Code and tables for the paper *Fourier fingerprints for labelling atomic force microscopy images of the
calcite–water interface with simulated hydration contrasts* (Irandoost *et al.*, submitted to Digital Discovery, [DOI]).

The workflow cuts in-liquid FM-AFM frames into 4 nm crops, keeps crops with a clean lattice (quality gate),
registers each crop to the calcite surface lattice, reduces it to a nine-site Fourier fingerprint, removes
fluctuations between nearly identical crops, labels the resulting crop representatives against a library of
simulated hydration contrasts, and groups them into contrast families.

## Setup

1. Python 3.12. Install the dependencies, with the versions used for the paper, from the repository root:
   ```bash
   pip install -r requirements.txt
   ```
2. Download the data from Zenodo (https://doi.org/10.5281/zenodo.25205323) and unzip every archive into one folder, the data root.
3. Set the data root in `datapath.py`:
   ```python
   DATAPATH = '/path/to/data/'
   ```
   Every script and notebook imports it with `from datapath import DATAPATH`. All addresses stored in the
   Dataframes are relative to this folder.
4. Run everything from the repository root. The heavy steps have SLURM scripts (`run-*.sh`, written for the
   Aalto Triton cluster); on another machine, you can run the Python script they call directly.

### Data root (Zenodo)

| Folder / file | Content |
|---|---|
| `RAW_cal23/`, `RAW_Cypher1/`, `RAW_JP/` | frequency-shift frames of datasets 1, 2 and 3, parsed from the instrument files |
| `CROPS_v-prod-01/`, `DESCRPT_v-prod-01/` | real-space crops and their Fourier maps |
| `CROPSreg_v-prod-01/`, `DESCRPTreg_v-prod-01/` | registered crops and their recomputed Fourier maps |
| `regvprod-01/` | registration log (`regLog_prod-01.csv`, tests 1 and 2 per crop), detected peaks, run constants |
| `simDesc_Crops_02.npz` | reference library: crops and Fourier maps of the simulated and experimental library images |
| `inspection/v-Train_slid23_ALL/` | the labelled crops and Fourier maps of the gate inspection (see below) |

Dataset names in the tables: `cal23` = dataset 1, `Cypher1` = dataset 2, `JP` = dataset 3.

## Workflow

Each step reads the table written by the step before it, in `Dataframes/`. The notebooks are guides: they
say which script to run, load its output and show the checks and inspection galleries.

| Step | Run | Writes |
|---|---|---|
| Crops and Fourier maps | `jobs_CRoPnFT.py` (`sbatch run-pre.sh`), from `Dataframes/df_Raw_FRQ_Prod.csv` | `CROPS_v-prod-01/`, `DESCRPT_v-prod-01/` in the data root |
| Quality gate | `C01_Gate.ipynb`: `gateGINI.py`, `gateElong.py` (`sbatch run-gate.sh`), reports, gated table | `df_GATE_gini.csv`, `df_GATE_elong.csv`, `df_gated.csv` |
| Registration | `C02_Registration.ipynb`: `jobs_REGnFT.py` (`sbatch run-reg.sh`) | registered maps and crops, `regvprod-01/`, `df_registered_prod-01.csv` |
| Fingerprints | `jobs_fp.py` (`sbatch run-fp.sh`) | `df_fp_FP01.csv` |
| Fluctuations, library, representatives, families | `C03_FPnConsensu.ipynb`: `fluctuation.py`, `library.py`, `representatives.py`, `families.py` (`sbatch run-clu.sh`), `family_tables.py` | `nn_survival.csv` (T1), `library_distances_C1.csv` (L), `representatives.csv`, `level1_T1.csv`, `library_labels.csv`, `families_30-50.csv`, `family_spans.csv`, `tables/family_tables.tex` |
| Figures | `python FigCodes/<script>.py` | `figures/` |

Shared modules: `roundness.py` (peak detection and elongation), `registration.py` (lattice fit and the two
registration tests), `fingerprint.py` (nine-site fingerprint), `distance.py` (distance between fingerprints).

The fingerprints of the reference library are in `Dataframes/df_fp_sim_FP01.csv`.

## Gate inspection

`inspection/v-Train_slid23_ALL/` holds the manual labels behind the two gate thresholds: `gini_key.csv` and
`gini_labels.csv` (236 crops, 24 shown twice) and `elong_key.csv` and `elong_labels.csv` (300 crops, 36 shown
twice). Each key lists the crop addresses, relative to the data root, and the statistics of each crop. The
labelled crops and Fourier maps are in the Zenodo record under the same path.

The labels were made on an earlier cropping of the data (`Train_slid23_ALL`). It differs from the published version only in the crop stride of dataset 3 (64 px before resampling, 1.25 nm after), so the thresholds carry over. The reports reproduce the
numbers in the paper:

```python
%run gate_report_gini.py  inspection/v-Train_slid23_ALL Dataframes/df_GATE_gini.csv  0.87
%run gate_report_elong.py inspection/v-Train_slid23_ALL Dataframes/df_GATE_elong.csv 1.159
```

A new inspection goes into its own folder, `inspection/v-<data version>/`. The sampling cells of
`C01_Gate.ipynb` refuse to write into a folder that already holds a key.

## Consensus cache

`Dataframes/consensus_cache/` holds the family assignment of each consensus window used in the paper.
`families.py` reuses a window if its file exists, so with the cache in place it only rebuilds the tables. To
recompute the consensus (about 1 h, `sbatch run-clu.sh`), delete or rename the folder first. Do the same after any
change to the inputs (new data version, T1, representatives), since the cache is not checked against them.

## Figures

| Script | Figure files |
|---|---|
| `distance_distribution.py` | `distance_distribution` |
| `sim2sim.py` | `Sim2Sim_C1` |
| `library_figures.py` | `library_simulations`, `SI_library_exp_grid` |
| `gallery_library.py` | `gallery_library`, `SI_gallery_exp` |
| `gallery_families.py` | `gallery_families`, `SI_gallery_families` |
| `dendrogram_families.py` | `dendrogram_families` |
| `trimap_families.py` | `trimap_reps` |

The gallery scripts first write a list of candidate crops (`python FigCodes/gallery_<name>.py list`) and then
draw the figure from it. They read the registered crops and `simDesc_Crops_02.npz` from the data root.

## Citation

[Reference of the paper.] Code: [DOI-code]. Data: https://doi.org/10.5281/zenodo.25205323.

