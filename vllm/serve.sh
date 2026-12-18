#!/bin/bash
# Start NemoChonk Nano on 2x RTX 3090 (TP2). Tunables via env.
MODEL=${MODEL:?set MODEL to the checkpoint folder}
OFFLOAD=${OFFLOAD:-9}
MAXLEN=${MAXLEN:-16384}
SEQS=${SEQS:-4}
EXTRA=${EXTRA:-}
LOG=${LOG:-./logs/serve.log}
mkdir -p "$(dirname "$LOG")"

export TRITON_DISABLE_GDC=1
export VLLM_LOGGING_LEVEL=${VLLM_LOGGING_LEVEL:-INFO}

exec vllm serve "$MODEL" \
  --served-model-name nemochonk-nano \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --tensor-parallel-size "${TP:-2}" \
  --language-model-only \
  --cpu-offload-gb "$OFFLOAD" \
  --max-model-len "$MAXLEN" \
  --max-num-seqs "$SEQS" \
  --gpu-memory-utilization ${UTIL:-0.95} \
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}" \
  $EXTRA > "$LOG" 2>&1
