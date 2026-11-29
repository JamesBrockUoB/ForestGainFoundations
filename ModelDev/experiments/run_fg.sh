#!/bin/bash
#SBATCH --job-name=fg
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --nodes=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#
# The one sbatch script for experiments and results. Run it from any folder that has a logs/ directory.
#
#   sbatch run_fg.sh losses --seeds 0 1 2 --then-confirm      sweep -> confirmation (holdout) -> report
#   sbatch run_fg.sh data-sources --from-confirmed --seeds 0 1 2
#   sbatch run_fg.sh evaluate --group <sweep group>           holdout + full validation, no retraining
#   sbatch run_fg.sh evaluate --group <group> --after-queue   ... once your queued jobs have ended
#   sbatch run_fg.sh resubmit experiment_manifests/<group>/manifest.json --array 12-14
#   sbatch run_fg.sh losses --seeds 0 1 2 --dry-run           print the sbatch calls only
#
# This job is a small launcher (no GPU): it submits the real jobs, which run this same script with their own
# resources. `bash run_fg.sh ...` does the same from the login node.
set -eo pipefail

source "${FG_CONDA_ACTIVATE:-$HOME/miniforge3/bin/activate}" "${FG_CONDA_ENV:-forest_gain_foundations}"
cd "${FG_ROOT:-/projects/b6be/jamesbrock.b6be/ForestGainFoundations/ModelDev}"

echo "job ${SLURM_JOB_ID:-local} task ${SLURM_ARRAY_TASK_ID:-none} on $(hostname): $*"

# Worker mode (used by the jobs the launcher submits): arguments go straight to Python.
if [[ "${1:-}" == "-m" || "${1:-}" == *.py ]]; then
    exec python -u "$@"
fi

# Launcher mode
if [[ " $* " == *" --execute "* && -n "${SLURM_JOB_ID:-}" ]]; then
    echo "--execute would train inside this CPU launcher job; leave it out to submit GPU jobs." >&2
    exit 2
fi
case "${1:-}" in
    resubmit | -h | --help | "") ;;
    *) [[ " $* " == *" --execute "* || " $* " == *" --submit "* ]] || set -- "$@" --submit ;;
esac
exec python -u -m experiments "$@"
