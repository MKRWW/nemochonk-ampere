# vLLM nightly + NemoChonk fork sources + Ampere/expert-cache patches.
# Build from the repository root after cloning Mistral's fork into ./fork:
#   docker build -f vllm/Dockerfile -t nemochonk-vllm:ampere .
FROM vllm/vllm-openai:nightly-5443de9e975463966b139b7d0432f074b3f0cfc2
COPY fork/vllm /tmp/fork-vllm
RUN SP=$(python3 -c "import vllm,os;print(os.path.dirname(vllm.__file__))") \
 && cd /tmp/fork-vllm \
 && find . \( -name "*.py" -o -name "*.json" -o -name "*.jinja" \) -exec sh -c 'mkdir -p "$0/$(dirname "$1")" && cp "$1" "$0/$1"' "$SP" {} \; \
 && rm -rf /tmp/fork-vllm
COPY vllm/patch_ampere.py vllm/ampere_mqa_logits.py vllm/expert_cache.py vllm/mem_trace.py vllm/route_stats.py /opt/ml5/
RUN python3 /opt/ml5/patch_ampere.py
