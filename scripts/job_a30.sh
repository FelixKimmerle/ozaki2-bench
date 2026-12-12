#!/bin/bash
#SBATCH -w simcl1n1                    # NVIDIA A30 (fallback: simcl1n2)
#SBATCH --exclusive=user
#SBATCH --cpus-per-task=16
#SBATCH --time=00:15:00                # Actual runtime is ~30-60 seconds
#SBATCH --job-name=ozaki2-a30
#SBATCH --output=results/ozaki2-a30-%j.out

set -euo pipefail

# Run from the ozaki2-bench directory (works whether submitted from ozaki2-bench/ or ozaki2-bench/scripts/)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SLURM_SUBMIT_DIR:-$SCRIPT_DIR/..}"
if [[ ! -f ozaki2_bench.cu ]]; then
    cd "$SCRIPT_DIR/.."
fi

mkdir -p results

echo "=== Ozaki II Benchmark on $(hostname) started at $(date) ==="
nvidia-smi
nvidia-smi -q -d CLOCK | head -n 40 || true

module use /usr/local.nfs/sgs/modulefiles
module load cuda/12.4.1 gcc/12.4.0

echo "=== Building & running FP32 + FP64 benchmark on NVIDIA A30 (sm_80, N = 256..12288) ==="
# Always rebuild nobcpp against the cluster's gcc/libstdc++ (avoids GLIBCXX mismatches if copied from another machine)
c++ -std=c++20 -O2 -o nobcpp nobcpp.cpp
./nobcpp release --gpu cuda --gpu-arch sm_80 run ozaki2_bench -- \
    --sizes 256,512,1024,2048,4096,8192,12288 \
    --reps 5 \
    --out-prefix results/a30

echo "=== Done at $(date) ==="
echo "Saved: results/a30_device.txt, results/a30_timing.csv, results/a30_accuracy.csv"
