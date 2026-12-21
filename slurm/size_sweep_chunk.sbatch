#!/bin/bash
# Runs manifest lines FIRST..LAST (0-based, inclusive) one after another in one allocation.
# Cheaper than an array when each run takes a minute or two and the queue is long.
# Finished runs are skipped by sweep_run.py, so a resubmit picks up where a chunk stopped.
#   sbatch --export=ALL,FIRST=0,LAST=99,SWEEP_MANIFEST=outputs/size_sweep/jobs/untrained.txt \
#       slurm/size_sweep_chunk.sbatch
#SBATCH --job-name=sweep-chunk
#SBATCH --partition=dgx-b200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=28
#SBATCH --mem=224G
#SBATCH --time=06:00:00
#SBATCH --output=outputs/size_sweep/slurm/%x_%j.out
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH=$HOME/miniconda3/bin:$PATH
source slurm/sweep_env.sh
set -u

CONFIG=${SWEEP_CONFIG:-configs/size_sweep.yaml}
MANIFEST=${SWEEP_MANIFEST:-outputs/size_sweep/jobs/manifest.txt}
nvidia-smi -L
failed=0
for ((i = FIRST; i <= LAST; i++)); do
    LINE=$(sed -n "$((i + 1))p" "$MANIFEST")
    [[ -z "$LINE" ]] && break
    read -r -a RUN_ARGS <<< "$LINE"
    echo "=== line $i: ${RUN_ARGS[*]}"
    # Exit 2 = does_not_fit (recorded in result.json); keep going on any failure.
    python scripts/sweep_run.py --config "$CONFIG" "${RUN_ARGS[@]}" --device cuda:0 \
        || { echo "=== line $i exited $?"; failed=$((failed + 1)); }
done
echo "=== done lines $FIRST..$LAST, $failed non-zero exits"
