#!/bin/bash

#SBATCH -J dask_job
#SBATCH -t 24:00:00
#SBATCH -N 1
#SBATCH -p gpu
#SBATCH -n 32
#SBATCH -A GEN011
#SBATCH -o out/job.out
#SBATCH -e out/job.err

#
# Based on an example from NERSC:
#
#    https://gitlab.com/NERSC/nersc-notebooks/-/tree/main/perlmutter/dask
#

truncate -s 0 out/job.err
truncate -s 0 out/job.out

module reset
module load python/3.7-anaconda3
module load openmpi/4.1.2
module load gcc/10.3.0  
module load netcdf-c/4.8.1

source activate /ccs/home/gabrielepadovani/envHPC

[[ ! -z "${SLURM_SUBMIT_DIR}" ]] && cd $SLURM_SUBMIT_DIR

echo "Starting scheduler..."

scheduler_file=./scheduler_file.json
rm -f $scheduler_file

#start scheduler
DASK_DISTRIBUTED__COMM__TIMEOUTS__CONNECT=3600s \
DASK_DISTRIBUTED__COMM__TIMEOUTS__TCP=3600s \
dask scheduler \
    --interface ib0 \
    --scheduler-file $scheduler_file &

dask_pid=$!

nworkers=1
echo "Starting workers"

DASK_DISTRIBUTED__COMM__TIMEOUTS__CONNECT=3600s \
DASK_DISTRIBUTED__COMM__TIMEOUTS__TCP=3600s \
srun dask worker \
    --scheduler-file $scheduler_file \
    --interface ib0 \
    --nworkers $nworkers &

echo "Running $1"
python3 $1 $scheduler_file $SLURM_NTASKS

echo "Killing scheduler"
kill -9 $dask_pid

conda deactivate

#
##- end
#