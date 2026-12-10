#!/bin/sh
#SBATCH --job-name=Tece
#SBATCH -N 1
#SBATCH -n 2
#SBATCH --output job%j.out
#SBATCH --error job1%j.err
#SBATCH -p gpu-v100-32gb
##SBATCH -p hulab-64core
#SBATCH --gres=gpu:1
##SBATCH --exclude=node398

#module load python3/anaconda/2023.1
#module load cuda/12.1
#source activate /work/aghoghoo/ENVs/magus_env

source activate /work/aghoghoo/ENVs/TECE/env
export PYTHONNOUSERSITE=1

python mace_eval_w_loop_20241029_specified_directory_equ_omat.py

#python energy_prediction.py
#python energy_stress_prediction_v2.py
