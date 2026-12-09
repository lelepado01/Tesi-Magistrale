#!/bin/bash -l

#SBATCH --account CLI900
#SBATCH -J pytorch_lightning 
#SBATCH -p gpu
#SBATCH --time=24:00:00 
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH -o out/job.out
#SBATCH -e out/job.err

truncate -s 0 out/job.err
truncate -s 0 out/job.out

unset SLURM_EXPORT_ENV
cd $SLURM_SUBMIT_DIR

#module reset
module load python/3.7-anaconda3
module load openmpi/4.1.2
module load gcc/10.3.0  
module load netcdf-c/4.8.1
module load cuda/11.2.2

source activate /ccs/home/gabrielepadovani/envHPC

srun --ntasks-per-node 1 python $1 --num_nodes 1
# srun --ntasks-per-node 4 python $1 --num_nodes 2

conda deactivate


