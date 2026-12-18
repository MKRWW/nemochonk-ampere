"""Ampere (SM86) patches for Mistral's NemoChonk vLLM fork.

Run inside the container after the fork's vllm/ package has been copied over
the base image. Each patch must match exactly the expected number of times.
"""
import importlib.util
import os
import shutil
import sys

BASE = os.path.dirname(importlib.util.find_spec("vllm").origin)
NV = os.path.join(BASE, "models", "mistral", "mistral_large5", "nvidia")

_AMPERE = (
    "    if current_platform.is_cuda() and current_platform.get_device_capability().major not in (9, 10):\n"
    "        from vllm.utils import ampere_mqa_logits as _ampere\n\n"
)
_AMPERE_TOPK = (
    "        from vllm.platforms import current_platform as _cp\n"
    "        from vllm.utils import ampere_mqa_logits as _ampere\n\n"
    "        if (_cp.is_cuda() and _cp.get_device_capability().major not in (9, 10)\n"
    "                and _ampere.use_torch_topk()):\n"
)

PATCHES = [
    # 1 Quant config: allow SM80+ (MXFP4 experts unpack via upstream methods).
    (
        os.path.join(NV, "mxfp4_routed_experts.py"),
        "    def get_min_capability(cls) -> int:\n        return 90\n",
        "    def get_min_capability(cls) -> int:\n        return 80\n",
        1,
    ),
    # 2 Packed MXFP4 routed experts: take the Hopper route (upstream
    #   Mxfp4MoEMethod) on every device below SM100.
    (
        os.path.join(NV, "mxfp4_routed_experts.py"),
        "            if current_platform.is_device_capability(90):\n"
        "                if self.packed_routed_experts:",
        "            if current_platform.get_device_capability().major != 10:\n"
        "                if self.packed_routed_experts:",
        1,
    ),
    # 3 Sparse-MQA backend: its Triton kernels also accept SM8x.
    (
        os.path.join(NV, "sparse_mqa.py"),
        "        return capability.major in (9, 10)\n",
        "        return capability.major in (8, 9, 10, 12)\n",
        1,
    ),
    # 4 Indexer: the fused Q-quant/K-cache Triton kernels store float8e4nv,
    #   which Triton has only from SM89; take the unfused CUDA-op path.
    (
        os.path.join(NV, "indexer.py"),
        "            self.is_fp8\n            and current_platform.is_cuda()\n",
        "            self.is_fp8\n            and current_platform.is_cuda()\n"
        "            and current_platform.has_device_capability(90)\n",
        1,
    ),
    # 5-7 DeepGEMM MQA logits: PyTorch versions below SM90.
    (
        os.path.join(BASE, "utils", "deep_gemm.py"),
        "    _lazy_init()\n    if _fp8_fp4_mqa_logits_impl is None:\n",
        _AMPERE
        + "        return _ampere.mqa_logits(q, kv, weights, cu_seqlen_ks,"
        " cu_seqlen_ke, max_seqlen_k, logits_dtype)\n"
        "    _lazy_init()\n    if _fp8_fp4_mqa_logits_impl is None:\n",
        1,
    ),
    (
        os.path.join(BASE, "utils", "deep_gemm.py"),
        "    _lazy_init()\n    if _fp8_fp4_paged_mqa_logits_impl is None:\n",
        _AMPERE
        + "        return _ampere.paged_mqa_logits(q, kv_cache, weights, context_lens,"
        " block_tables, max_model_len, logits_dtype, indices)\n"
        "    _lazy_init()\n    if _fp8_fp4_paged_mqa_logits_impl is None:\n",
        1,
    ),
    (
        os.path.join(BASE, "utils", "deep_gemm.py"),
        "    _lazy_init()\n    if _get_paged_mqa_logits_metadata_impl is None:\n",
        _AMPERE
        + "        return _ampere.get_paged_mqa_logits_metadata(context_lens)\n"
        "    _lazy_init()\n    if _get_paged_mqa_logits_metadata_impl is None:\n",
        1,
    ),
    # 8-9 Indexer top-k: PyTorch below SM90 (ML5_AMPERE_TORCH_TOPK=0 keeps
    #   the CUDA kernels).
    (
        os.path.join(BASE, "model_executor", "layers", "indexer_topk.py"),
        "        num_rows = logits.shape[0]\n"
        "        backend = self.resolve_prefill_backend(",
        _AMPERE_TOPK
        + "            _ampere.topk_rows(logits, row_starts, row_ends, topk_indices,"
        " topk_tokens)\n            return\n"
        "        num_rows = logits.shape[0]\n"
        "        backend = self.resolve_prefill_backend(",
        1,
    ),
    (
        os.path.join(BASE, "model_executor", "layers", "indexer_topk.py"),
        "        backend = self.resolve_backend(logits, topk_tokens, logits.shape[0])\n"
        "        logger.info_once(\"Sparse indexer decode top-k backend: %s\", backend)\n",
        _AMPERE_TOPK
        + "            _ampere.topk_rows(logits, None,"
        " self._row_ends(seq_lens, next_n, logits.shape[0]), topk_indices, topk_tokens)\n"
        "            return\n"
        "        backend = self.resolve_backend(logits, topk_tokens, logits.shape[0])\n"
        "        logger.info_once(\"Sparse indexer decode top-k backend: %s\", backend)\n",
        1,
    ),
    # 10 Expert cache hook after weight processing (ML5_EXPERT_ORDER).
    (
        os.path.join(BASE, "model_executor", "model_loader", "base_loader.py"),
        "        model = model.eval()\n        bind_model_loader(model, self)\n",
        "        from vllm.models.mistral.mistral_large5.nvidia import expert_cache\n\n"
        "        expert_cache.apply(model)\n"
        "        model = model.eval()\n        bind_model_loader(model, self)\n",
        1,
    ),
    # 11 Prompt logprobs: score 128 rows per chunk instead of 1024. The
    #   warmup sizes the KV cache from this step's peak: full-vocab logits
    #   for 1024 rows plus the TP all-gather hold ~2.5 GiB per GPU.
    (
        os.path.join(BASE, "v1", "worker", "gpu", "sample", "prompt_logprob.py"),
        "\nCHUNK_SIZE = 1024\n",
        "\nCHUNK_SIZE = 128\n",
        1,
    ),
]

MODULES = [
    (
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "ampere_mqa_logits.py"),
        os.path.join(BASE, "utils", "ampere_mqa_logits.py"),
    ),
    (
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "expert_cache.py"),
        os.path.join(NV, "expert_cache.py"),
    ),
    (
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "mem_trace.py"),
        os.path.join(NV, "mem_trace.py"),
    ),
]


def main() -> int:
    failed = 0
    for src, dst in MODULES:
        shutil.copyfile(src, dst)
        print(f"installed: {os.path.basename(dst)}")
    moe = os.path.join(NV, "moe.py")
    with open(moe, encoding="utf-8") as f:
        moe_text = f.read()
    marker = "# --- route stats ---\n"
    if marker in moe_text:
        moe_text = moe_text[: moe_text.index(marker)]
    stats_src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "route_stats.py")
    with open(stats_src, encoding="utf-8") as f:
        moe_text += "\n" + marker + f.read()
    with open(moe, "w", encoding="utf-8") as f:
        f.write(moe_text)
    print("installed: route stats in moe.py")
    for path, old, new, count in PATCHES:
        with open(path, encoding="utf-8") as f:
            text = f.read()
        if new in text:
            print(f"already patched: {os.path.basename(path)}")
            continue
        found = text.count(old)
        if found != count:
            print(f"MISMATCH {os.path.basename(path)}: expected {count}, found {found}")
            failed += 1
            continue
        with open(path, "w", encoding="utf-8") as f:
            f.write(text.replace(old, new))
        print(f"patched: {os.path.basename(path)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
