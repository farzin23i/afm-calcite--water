#!/bin/bash
#SBATCH --job-name=reg01
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=out/reg01_%j.out

# one numpy thread per joblib worker, to avoid oversubscription
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1


module load scicomp-python-env

# # test first:  sbatch run-reg.sh 3
python jobs_REGnFT.py "$@"
