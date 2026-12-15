#!/bin/bash
#SBATCH --job-name=Pre-jobs_00
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=out/Pre-jobs_00

# one numpy thread per joblib worker, to avoid oversubscription
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1


module load scicomp-python-env

python jobs_CRoPnFT.py "$@"