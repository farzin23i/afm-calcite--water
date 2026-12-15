#!/bin/bash
#SBATCH --job-name=gate
#SBATCH --output=out/gate-%j.out
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=00:30:00

# one numpy thread per joblib worker, to avoid oversubscription
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1


module load scicomp-python-env

# python gateGINI.py
python gateElnog.py