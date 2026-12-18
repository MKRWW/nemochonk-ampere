#!/bin/bash
# Start the pruned NemoChonk Nano on two GPUs in the patched container.
#
# Usage: MODEL_DIR=/path/to/nc-geo384m ./run.sh <resident experts> <MTP tokens, 0 = off> [max model len]
# Optional env: GPUS (0,1), TP (2), SEQS (4), UTIL (0.98), HOST (127.0.0.1), PORT (8000),
# IMAGE, EXPERT_ORDER, EXTRA_ARGS (more vLLM flags), VLLM_API_KEY, ML5_AMPERE_TORCH_TOPK,
# ML5_ROUTE_STATS / ML5_REAP_STATS / ML5_REAP_CHECK / ML5_MEM_TRACE.
#
# Measured on 2x RTX 3090 (24 GB):
#   ./run.sh 376 1            fast: ~90 tok/s, 16K per request, ~21K KV tokens
#   SEQS=2 ./run.sh 352 0 65536   long context: ~70-76 tok/s, 64K per request, ~200K KV tokens
#   SEQS=1 ./run.sh 344 1 98304   96K per request with MTP, ~71-79 tok/s
set -euo pipefail
R=${1:-384}; SPEC=${2:-0}; MAXLEN=${3:-16384}
MODEL_DIR=${MODEL_DIR:?set MODEL_DIR to the pruned checkpoint folder}
IMAGE=${IMAGE:-nemochonk-vllm:ampere}
GPUS=${GPUS:-0,1}
HERE=$(cd "$(dirname "$0")" && pwd)
# Expert order for the cache; it fits only the 384-expert checkpoint built here.
# EXPERT_ORDER= (empty) turns the cache off, e.g. for the original model.
ORDER=${EXPERT_ORDER-/nc/data/expert_order_geo384.pt}
# Statistics and debug switches go through when set. The repository is mounted
# read-only; only /nc/logs and /nc/stats (./logs, ./stats) are writable, so point
# ML5_REAP_STATS, ML5_ROUTE_STATS and ML5_MEM_TRACE there (e.g. /nc/stats).
PASS=()
for v in ML5_ROUTE_STATS ML5_REAP_STATS ML5_REAP_CHECK ML5_MEM_TRACE VLLM_API_KEY; do
  if [ -n "${!v:-}" ]; then export "$v"; PASS+=(-e "$v"); fi  # name only: docker copies the value
done
EXTRA="--moe-backend humming --kv-cache-dtype bfloat16 --kernel-config.enable_jit_warmup=False --cpu-offload-params embed_tokens"
EXTRA="$EXTRA ${EXTRA_ARGS:-}"
if [ "$SPEC" != "0" ]; then
  EXTRA="$EXTRA --speculative-config {\"method\":\"mtp\",\"num_speculative_tokens\":$SPEC}"
fi
docker rm -f nemochonk >/dev/null 2>&1 || true
mkdir -p "$HERE/logs" "$HERE/stats"
docker run -d --name nemochonk --gpus "\"device=$GPUS\"" --ipc=host --ulimit memlock=-1 \
  --network host -v "$MODEL_DIR":/model:ro -v "$HERE":/nc:ro -v "$HERE/logs":/nc/logs -v "$HERE/stats":/nc/stats \
  -e MODEL=/model -e OFFLOAD=1 -e UTIL="${UTIL:-0.98}" -e MAXLEN="$MAXLEN" -e SEQS="${SEQS:-4}" \
  -e HOST="${HOST:-127.0.0.1}" -e PORT="${PORT:-8000}" \
  -e TP="${TP:-2}" -e ML5_EXPERT_ORDER="$ORDER" -e ML5_EXPERT_RESIDENT="$R" \
  -e ML5_AMPERE_TORCH_TOPK="${ML5_AMPERE_TORCH_TOPK:-0}" -e "EXTRA=$EXTRA" -e LOG=/nc/logs/serve.log \
  ${PASS[@]+"${PASS[@]}"} \
  --entrypoint bash "$IMAGE" /nc/vllm/serve.sh
echo "started; log: $HERE/logs/serve.log"
