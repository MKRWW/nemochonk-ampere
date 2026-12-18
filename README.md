# NemoChonk Nano on two RTX 3090s

Patches and tools to run Mistral's **NemoChonk-Nano-95B-A7B-Preview** (95B parameters, 6.7B active, MoE with 512 MXFP4 experts per layer, DSA sparse attention, MTP) in **vLLM on Ampere GPUs**: two RTX 3090 with 24 GB each.

The model and Mistral's vLLM fork target Hopper and Blackwell. This repository contains:

- **`vllm/`**: patches that make the fork run on SM80/SM86 (and SM120), a PyTorch replacement for the DeepGEMM indexer logits, a hot/cold expert cache, a smaller warmup peak, and a Dockerfile.
- **`reap/`**: REAP expert pruning. It builds calibration and evaluation sets, collects saliency statistics inside vLLM, prunes the checkpoint, and evaluates the result (teacher-forced NLL, GSM8K).
- **`data/`**: the REAP statistics and the expert order we measured. You can prune without running the calibration yourself.
- **`bench/`**: a small speed benchmark and a request helper.

No model weights are included. The model is published by Mistral under its own license; read and accept it before you download.

## Results (2× RTX 3090, PCIe 3.0, 250 W)

Decode speed in tokens/s for three prompts: a short Python function (~400 tokens), a German explanation (~900 tokens), and a long English story (~1500 tokens).

| Setup | Short / German / Long | Context |
|---|---|---|
| Original 512 experts, experts offloaded to host (UVA) | 17–21 | – |
| Original, hot/cold expert cache, 288 of 512 experts in VRAM | 29 / 41 / 33 | – |
| Pruned to 384 experts, 304 in VRAM | 34 / 55 / 72 | – |
| Pruned 384, all in VRAM (warmup fix + host embedding) | 45 / 78 / 86 | 64K KV tokens at 8K max len |
| **Pruned 384, 376 in VRAM, MTP 1 token** | **49 / 90 / 92** | 16K per request, ~21K KV tokens |
| Pruned 384, 352 in VRAM, no MTP | 35 / 69 / 76 | 64K per request, ~200K KV tokens |
| Pruned 384, 344 in VRAM, MTP 1 token | 31 / 71 / 79 | 96K per request, ~125K KV tokens |

A needle-in-a-haystack test at 43K prompt tokens returns the right answer. Prefill for that prompt takes 14 s, because the indexer logits run in PyTorch instead of FP8 tensor-core kernels.

Quality of the pruned model compared with the original. NLL is measured on the original model's own answers to held-out prompts from `reap/eval_build.py` and `reap/eval_de.py` (lower is better). 169 prompts had a usable reference answer (25.5K answer tokens); the rest ended inside the reasoning at the 1536-token limit and are skipped. GSM8K uses 250 held-out questions at temperature 0.

| Variant | NLL all | NLL German answer (`de_from_en`) | NLL code | NLL math | GSM8K |
|---|---|---|---|---|---|
| Original (512) | 3.336 | 3.509 | 2.694 | 1.400 | 97.6 % |
| 384, mean saliency | 3.628 | 4.173 | 2.573 | 1.434 | 97.2 % |
| 384, summed saliency | 3.558 | 3.717 | 2.971 | – | 96.8 % |
| **384, geometric mean of both (used here)** | **3.571** | **3.814** | **2.839** | **1.398** | **96.8 %** |
| 352, geometric mean | 3.777 | 3.996 | 3.200 | 1.636 | 96.8 % |

German breaks first when you prune with English-heavy calibration data. The mean-saliency variants at 384 and 320 experts produced word glitches in German. The geometric-mean variant, calibrated with an additional German set, writes clean German.

## What the patches do

`vllm/patch_ampere.py` applies text patches to the installed fork and fails loudly if an anchor does not match. In short:

1. **MXFP4 experts below SM90** (patches 1–2): the quant method accepts SM80+. Every device other than SM100 takes the Hopper route, the upstream MXFP4 MoE method, which runs with `--moe-backend humming`.
2. **Sparse-MQA and indexer kernels** (patches 3–4): the sparse-MQA Triton kernels also accept SM8x. The indexer skips the fused Q-quant/K-cache Triton kernels, which store `float8e4nv` (available in Triton only from SM89), and takes the unfused CUDA-op path.
3. **Indexer logits** (patches 5–7): on every CUDA device other than SM90/SM100 (so also SM120), DeepGEMM's `fp8_fp4_mqa_logits` and `fp8_fp4_paged_mqa_logits` go to `ampere_mqa_logits.py`. It is a PyTorch version with the same math: FP8 E4M3 converted to FP32, per-head `relu(q·k)`, weighted sum, per-token K scale. The non-paged form works in row blocks, so a 40K+ token prefill does not hold several `[rows, keys]` FP32 temporaries at once.
4. **Indexer top-k** (patches 8–9): an optional PyTorch top-k on the same devices, switched on with `ML5_AMPERE_TORCH_TOPK=1`. By default the fork's CUDA top-k kernels run; they work on Ampere and are what every result here used. The PyTorch path is not covered by those results.
5. **Expert cache** (patch 10): a model-loader hook calls `expert_cache.apply(model)` after weight processing. Experts in every MoE layer are permuted by routing frequency (`ML5_EXPERT_ORDER`), and router rows and biases are permuted with them. Each expert tensor gets one CUDA virtual-memory range: the first `ML5_EXPERT_RESIDENT` experts are backed by device memory, the rest by pinned host memory. The MoE kernel sees one contiguous tensor. The MTP drafter's experts stay as they are.
6. **Warmup peak** (patch 11): prompt-logprob chunking goes from 1024 to 128 rows. vLLM sizes the KV cache from the warmup's transient peak. For 1024 rows, the full-vocabulary (262,144) FP32 logits plus the tensor-parallel all-gather held about 2.5 GiB per GPU. After the change, the reserve drops from 2.85 GiB to 0.67 GiB.
7. **Instrumentation:** `route_stats.py` is appended to the fork's `moe.py`. It counts routes (`ML5_ROUTE_STATS=<dir>`) and collects REAP saliency (`ML5_REAP_STATS=<dir>`). `mem_trace.py` records the CUDA allocator history during startup and analyzes the peak (`ML5_MEM_TRACE=<dir>`, with `run.sh` under `/nc/logs` or `/nc/stats`, the only writable mounts; then `python3 /opt/ml5/mem_trace.py <snapshot.pkl>` inside the container, since it needs torch).

Also needed at runtime: `--kv-cache-dtype bfloat16` (there is no FP8 KV on Ampere), `--kernel-config.enable_jit_warmup=False`, and `--cpu-offload-params embed_tokens`. The embedding table goes to host memory, where only one row is read per token; this frees 0.75 GiB per GPU.

## Recipe

### 1. Build the image

```bash
git clone https://github.com/mistral/Mistral5-NemoChonk-Preview fork
git -C fork checkout 16916ca8
docker build -f vllm/Dockerfile -t nemochonk-vllm:ampere .
```

The Dockerfile copies the fork's `vllm/` package over the vLLM nightly it is based on, then runs `patch_ampere.py`. Every patch line must report `patched` or `already patched`.

### 2. Download and prune the model

Keep the model folders outside the repository: the build context and git should never see them.

```bash
mkdir -p ../models
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir ../models/NemoChonk-Nano
docker run --rm -v "$PWD":/nc -v "$PWD/../models":/models -w /nc --entrypoint bash \
  -e PRUNE_SCORE=geo -e PRUNE_MTP_ONLY=data/reap_mtp.pt nemochonk-vllm:ampere -c \
  "python3 reap/prune_ckpt.py /models/NemoChonk-Nano data/reap_calib.pt+data/reap_de.pt,data/reap_mtp.pt 384 /models/nc-geo384m"
```

Then set `"fp8_kv_cache": false` in both `dsa` sections of `nc-geo384m/params.json` (top level and `mtp`); Ampere has no FP8 KV cache, so do the same in any checkpoint you serve on it, the original included. The container runs as root, so the new folder belongs to root: edit with `sudo`, or add `--user "$(id -u):$(id -g)"` to the `docker run`. The pruned checkpoint is about 48 GB, down from 59 GB. It keeps the MTP layer, which is pruned with its own statistics.

`prune_ckpt.py` takes a comma-separated list of statistics files. It normalizes each file's scores by their median and combines the files by maximum. Files joined with `+` are pooled first by adding their sums; they must cover the same layers. `PRUNE_SCORE` is `mean`, `sum` or `geo`. Every file that has MTP-layer statistics contributes to the MTP layer. A file named in `PRUNE_MTP_ONLY` contributes only there and is skipped for the main layers. Of the shipped files, only `reap_mtp.pt` has MTP statistics.

### 3. Run

Pick one setup; starting another replaces the running container:

```bash
MODEL_DIR=$PWD/../models/nc-geo384m ./run.sh 376 1                # fast
# or: SEQS=2 MODEL_DIR=$PWD/../models/nc-geo384m ./run.sh 352 0 65536   # long context
```

Loading takes a few minutes. Wait until the server answers, then benchmark:

```bash
until curl -sf http://127.0.0.1:8000/health >/dev/null; do sleep 10; done
bench/bench.sh
```

The server listens on `127.0.0.1:8000` (OpenAI API, served model name `nemochonk-nano`). Set `HOST=0.0.0.0` to expose it, and then also set `VLLM_API_KEY`, which `run.sh` passes into the container: the server has no authentication otherwise. `run.sh` hands it to docker by name, so the key stays off the command line and out of the startup log; anyone with docker access can still read it with `docker inspect`. vLLM checks the key only on `/v1/*`; `/health`, `/metrics` and `/version` stay open. The scripts in `bench/` and `reap/` send no key and are meant for a server on `127.0.0.1`.

`data/expert_order_geo384.pt` fits only the 384-expert checkpoint built in step 2. The cache refuses other expert counts and leaves the experts in place. Set `EXPERT_ORDER=` (empty) to turn it off.

How many experts fit in VRAM depends on the context you reserve. Every 16 experts per layer moved to host memory free about 0.7 GiB per GPU, which is roughly 13K more KV tokens. Experts left on the host are fetched over PCIe at every step that routes to them.

## Calibrating yourself

The builders and clients run on the host and need Python 3.10+ with `pyarrow`; the downloads use the `hf` CLI (`pip install pyarrow huggingface_hub`).

The statistics in `data/` came from the original, unpruned model on one 96 GB GPU (`TP=1`; the REAP hook runs on one GPU only). Sources:

| Source | Use | Hugging Face dataset | File under `<raw dir>` |
|---|---|---|---|
| Code instructions | 220 prompts | `theblackcat102/evol-codealpaca-v1` | `code/train.jsonl` |
| English chat | 160 prompts | `HuggingFaceH4/ultrachat_200k` (test_sft) | `ultrachat/data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet` |
| German chat | 180 prompts | `OpenAssistant/oasst2` (German roots) | `oasst/2023-11-05_oasst2_ready.trees.jsonl.gz` |
| Math | 60 prompts | `openai/gsm8k` (test) | `gsm8k/main/test-00000-of-00001.parquet` |
| Tool calls | 100 prompts | `NousResearch/hermes-function-calling-v1` (single turn) | `tools/func-calling-singleturn.json` |
| Mixed | 24 prompts | `reap/route_prompts.py` | – |

Download each with `hf download <dataset> --repo-type dataset --local-dir <raw dir>/<folder>`. If a dataset has changed since, adjust the file names in the builders.

Start the original model with statistics on. The hooks need eager mode, and paths are inside the container (`/nc/stats` is `./stats` in the repository):

```bash
mkdir -p stats
TP=1 GPUS=0 EXPERT_ORDER= EXTRA_ARGS=--enforce-eager ML5_REAP_STATS=/nc/stats \
  MODEL_DIR=$PWD/../models/NemoChonk-Nano ./run.sh 0 0
```

The hook writes `stats/reap_<server pid>.pt`: every 1000 MoE calls, and on the next request after `stats/SAVE` appears. `stats/RESET` zeroes the counters on the next request. Once `/health` answers (as in step 3), collect one file per prompt set:

```bash
python3 reap/calib_build.py <raw dir> calib.jsonl              # 744 prompts, seed 0
python3 reap/calib_de.py <raw dir> calib.jsonl calib_de.jsonl  # German answers

collect() {  # <prompt set> <answers> <statistics file>
  touch stats/RESET
  python3 reap/calib_run.py "$1" "$2" 32 4096
  touch stats/SAVE; python3 bench/ask.py "ok" 1 >/dev/null     # one request triggers the save
  cp "$(ls -t stats/reap_*.pt | head -1)" "$3"
}
collect calib.jsonl answers.jsonl reap_calib.pt
collect calib_de.jsonl answers_de.jsonl reap_de.pt
```

For `reap_mtp.pt`, stop the server, start it the same way with `./run.sh 0 1` (MTP drafting on, so the MTP layer routes tokens too), and run `collect calib.jsonl answers_mtp.jsonl reap_mtp.pt`.

For evaluation, build a held-out set and keep the original model's answers to it:

```bash
python3 reap/eval_build.py <raw dir> calib.jsonl eval.jsonl         # held-out, seed 1
python3 reap/eval_de.py <raw dir> eval_de.jsonl calib.jsonl calib_de.jsonl eval.jsonl   # 60 German-answer prompts, seed 4
cat eval.jsonl eval_de.jsonl > eval_all.jsonl
python3 reap/calib_run.py eval_all.jsonl eval_answers.jsonl 32 1536  # reference answers, original model
```

Then serve a pruned checkpoint and score those answers and GSM8K:

```bash
python3 reap/eval_nll.py eval_answers.jsonl nll.json
python3 reap/eval_gsm8k.py <raw dir>/gsm8k/main/test-00000-of-00001.parquet calib.jsonl 250 gsm8k.json
```

The REAP hook runs a second expert pass per MoE layer to get each selected expert's output norm. The saliency of an expert is its mean over routed tokens of gate weight × ‖expert output‖. With `ML5_REAP_CHECK=1` the hook prints the reconstruction error against the real MoE output; ours was 0.002–0.004.

## Limits

- One user at a time for long contexts. Our own long coding sessions have a median context of about 65K tokens, and 128K covers 90 % of them. A 128K request fits the KV cache only once.
- Prefill is slow at long context, because the indexer runs in PyTorch.
- MTP helps only when (almost) all experts are in VRAM. With experts on the host it made decoding slower.
- Tested with the fork at `16916ca8` and the vLLM nightly named in the Dockerfile. Other versions will likely move the patch anchors.

## License

Apache License 2.0, like vLLM. The model weights are not part of this repository and come under Mistral's license.
