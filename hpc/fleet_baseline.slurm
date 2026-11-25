#!/bin/bash
# Phase 2 fleet baseline on CÉCI Lyra (ULB), SLURM job array. See temp_phase2_log.md section 5.
#
# Lyra (checked 8 Nov 2026): partition batch (default, 5 days max) and debug (1 h, 16 cores
# per user); 256 cores per user (QOS normal); nodes have 32 cores and 132 GB; Rocky Linux 9.8;
# no Gurobi/EnergyPlus/Python 3.13 modules, so our own ~/miniforge3 is used.
#
# Submit from the repo root. SLURM opens --output before the script runs, so logs/ must
# exist first. --export=ALL keeps PATH/HOME etc.; without ALL only the listed variables go.
#   mkdir -p logs
#   sbatch --export=ALL,YEAR=2023 hpc/fleet_baseline.slurm
#   sbatch --export=ALL,YEAR=2022 hpc/fleet_baseline.slurm
# Smoke test first (1 week, 2 houses per stratum, one task on the debug partition):
# (debug: 1 job at a time per user, 1 h, nodes of 16 cores / 64 GB but -c 16 is refused; -c 8 works)
#   sbatch --array=0 --partition=debug --cpus-per-task=8 --mem-per-cpu=1500M --time=01:00:00 \
#       --export=ALL,YEAR=2023,EXTRA="--houses smoke --days 7 --name smoke_2023 --n-shards 1" hpc/fleet_baseline.slurm
# (EXTRA's --n-shards 1 comes after the script's --n-shards 2; argparse keeps the last one.)
# NEVER put commas inside --export: sbatch splits --export on commas, so
# --export=ALL,EXTRA="--houses 2,10,31" passes only "--houses 2" and drops the rest
# (job 2073812, 19 Nov: ran house 2 alone in the default folder). With a house list, set
# the variables in the shell and pass --export=ALL, which forwards them unchanged:
#   YEAR=2023 EXTRA="--solver highs --houses 2,10,31 --name test --n-shards 1" \
#       sbatch --array=0 --export=ALL hpc/fleet_baseline.slurm
# Resubmit only one task: --array=1 (the script always passes --n-shards 2, so task k
# still takes houses k, k+2, ...; keep it equal to the size of --array=0-1).
#
# Resumable: resubmitting the same command only runs houses without a house_{n}.json, and
# stops if a done house was saved with other settings (e.g. a smoke test in the same folder).
#
# Sizing (8 Nov, after two failed full runs): two hard limits.
#  1. Gurobi academic WLS licence: "session baseline 2" = at most 2 MACHINES at once (all
#     processes on one node share a session). 16 tasks on 16 nodes failed with "Too many
#     sessions, 5 active sessions for a baseline of 2" (+ "Rate limit reached"). So 2 tasks.
#  2. ulimit -u = 300 processes+threads per user per node; a full-year task used ~184 threads
#     at 16 workers (~11.5 per house); 24 workers peaked at 272 (job 1988356), too close
#     to 300 for an unattended run, so 20 workers (~230).
# -> 2 tasks x 20 workers = 40 houses at once; 250 houses per task, heaviest first; ~30 min
# per heavy house-year on Lyra -> ~5-5.5 h per task. --time has a margin.
# Memory: ~0.6 GB per worker measured, Gurobi SoftMemLimit allows 2 GB per solve:
# 3 GB per core = 60 GB per task (nodes have 132 GB).

#SBATCH --job-name=fleet_baseline
#SBATCH --partition=batch
#SBATCH --array=0-1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem-per-cpu=3000M
#SBATCH --time=12:00:00
#SBATCH --output=logs/fleet_%A_%a.out

set -euo pipefail

source ~/miniforge3/etc/profile.d/conda.sh
set +u  # some conda activation scripts read unset variables
conda activate belgian_dwellings
set -u

# Gurobi academic WLS licence 2882419 (expires 7 Feb 2027, extendable; WLS needs internet on
# the node). The file holds a secret: chmod 600, never commit it.
export GRB_LICENSE_FILE=$HOME/gurobi.lic

# EnergyPlus temp run folders (tempfile) on the node-local disk, not the shared filesystem.
export TMPDIR="${LOCALSCRATCH:-${TMPDIR:-/tmp}}"

# One Gurobi thread per house, and keep numpy/BLAS from spawning extra threads per worker.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# Cap the other per-process thread pools too. The first full run (job 1988317, 8 Nov) failed
# every house with "thread creation failed (11)" / EAGAIN: each house process imports polars
# (paper forecaster.py) and pyarrow, which start pools sized to the node's cores plus jemalloc
# background threads, and 16 such processes hit the per-user thread limit.
export POLARS_MAX_THREADS=1 RAYON_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 ARROW_IO_THREADS=1
export _RJEM_MALLOC_CONF=background_thread:false   # polars' jemalloc: no background threads
echo "thread limit (ulimit -u): $(ulimit -u)  cgroup pids.max: $(cat /sys/fs/cgroup/pids.max 2>/dev/null || echo n/a)"
# Lyra: ulimit -u = 300 processes+threads per user PER NODE, shared by all my tasks on that
# node. Log my thread count on this node every 15 s to see the headroom.
(while sleep 15; do echo "threads on $(hostname): $(ps -L -u "$USER" --no-headers | wc -l)"; done) &
MONITOR=$!
trap 'kill $MONITOR 2>/dev/null' EXIT

echo "node $(hostname)  task ${SLURM_ARRAY_TASK_ID:-}  cpus ${SLURM_CPUS_PER_TASK}  TMPDIR $TMPDIR"
python -u -m experiments.fleet_baseline --year "${YEAR:?set YEAR=2022 or 2023}" \
    --workers "${SLURM_CPUS_PER_TASK}" --n-shards 2 ${EXTRA:-}
