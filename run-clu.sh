#!/bin/bash
#SBATCH --job-name=clu
#SBATCH --output=out/clu-%j.out
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00

# the consensus is single-threaded; a stopped job continues from Dataframes/consensus_cache/ when resubmitted
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

module load scicomp-python-env

python families.py
