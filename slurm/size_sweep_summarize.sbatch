#!/bin/bash
# Record summaries sized to cartridge slot counts (one vLLM server running the summarizer).
#SBATCH --job-name=sweep-summarize
#SBATCH --partition=dgx-b200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=28
#SBATCH --mem=224G
#SBATCH --time=04:00:00
#SBATCH --output=outputs/size_sweep/slurm/%x_%j.out
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH=$HOME/miniconda3/bin:$PATH
source slurm/sweep_env.sh
# FlashInfer JIT kernels link libcudart.so.12, and the cuda module does not put it on the path.
export LD_LIBRARY_PATH=${CUDA_HOME}/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
set -u

SUMMARIZER=${SUMMARIZER:-Qwen/Qwen3-8B}
PORT=${CARTRIDGES_VLLM_PORT:-$(python -c "import socket; s=socket.socket(); s.bind(('127.0.0.1', 0)); print(s.getsockname()[1])")}
API_KEY=cartridges-local

# Own process group, so cleanup also stops vLLM's EngineCore child.
setsid python scripts/serve_vllm.py --model "$SUMMARIZER" --port "$PORT" \
    --api-key "$API_KEY" --gpu-memory-utilization 0.85 &
VLLM_PID=$!
trap 'kill -- -$VLLM_PID 2>/dev/null || true' EXIT

for _ in $(seq 1 120); do
    if curl -sf -H "Authorization: Bearer $API_KEY" "http://127.0.0.1:$PORT/v1/models" >/dev/null; then
        break
    fi
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
        echo "vLLM server exited during startup" >&2
        exit 1
    fi
    sleep 10
done
curl -sf -H "Authorization: Bearer $API_KEY" "http://127.0.0.1:$PORT/v1/models" >/dev/null \
    || { echo "vLLM server not ready after 20 minutes" >&2; exit 1; }

# SUMMARIZE_ARGS: e.g. "--slots 512 1024 1435 2826 --patients 1 2 3".
python scripts/sweep_summarize.py --base-url "http://127.0.0.1:$PORT/v1" \
    --summarizer "$SUMMARIZER" ${SUMMARIZE_ARGS:-}
