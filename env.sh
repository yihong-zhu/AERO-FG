#!/bin/bash
module load cuda/12.4.0
module load gcc/12.4.0
module load eigen/3.4.0
module load nsight-systems/2024.4

# set number of openMP threads to the number of CPUs allocated by SLURM
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK 

nvcc --version
nvidia-smi