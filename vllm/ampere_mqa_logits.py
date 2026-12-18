"""DSA indexer MQA logits for GPUs without DeepGEMM (SM8x), in PyTorch.

Drop-in for the SM90 forms of DeepGEMM's `fp8_fp4_mqa_logits` and
`fp8_fp4_paged_mqa_logits`: FP8 E4M3 Q with its scale folded into `weights`,
FP8 E4M3 K with one FP32 scale per token. E4M3 converts to FP32 exactly and the
products accumulate in FP32, as DeepGEMM's do.

    logits[m, n] = k_scale[n] * sum_h weights[m, h] * relu(q[m, h] . k[n])
"""

import torch

_NEG_INF = float("-inf")
# Elements per [rows, keys] temporary in mqa_logits (64 MiB in FP32).
_BLOCK_ELEMS = 16 * 2**20


def get_paged_mqa_logits_metadata(context_lens: torch.Tensor) -> torch.Tensor:
    """No SM scheduling here; callers only pass the tensor back in."""
    return torch.zeros((1, 2), dtype=torch.int32, device=context_lens.device)


def mqa_logits(
    q: tuple[torch.Tensor, torch.Tensor | None],
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    max_seqlen_k: int,
    logits_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    q_vals, q_scale = q
    if q_scale is not None:
        raise NotImplementedError("Ampere MQA logits take FP8 Q only")
    k_vals, k_scale = kv
    num_rows, num_heads, _ = q_vals.shape
    num_keys = k_vals.shape[0]
    # The fork passes the chunk's longest key range here (>= 1 for any real
    # prefill); DeepGEMM's max_seqlen_k=0 full-width form is not used.
    out = torch.full(
        (num_rows, max_seqlen_k), _NEG_INF, dtype=torch.float32, device=q_vals.device
    )
    if num_rows == 0 or num_keys == 0 or max_seqlen_k == 0:
        return out.to(logits_dtype)
    keys = k_vals.view(torch.float8_e4m3fn).float()
    k_sc = k_scale.view(torch.float32).reshape(1, num_keys)
    w = weights.float()
    # Rows in blocks: a long prefill would otherwise hold several
    # [rows, keys] FP32 temporaries at once (GiBs at 40K+ tokens).
    step = max(1, _BLOCK_ELEMS // max(num_keys, max_seqlen_k))
    arange = torch.arange(max_seqlen_k, device=q_vals.device).view(1, -1)
    for r0 in range(0, num_rows, step):
        r1 = min(num_rows, r0 + step)
        logits = torch.zeros((r1 - r0, num_keys), dtype=torch.float32, device=q_vals.device)
        for h in range(num_heads):
            qh = q_vals[r0:r1, h, :].view(torch.float8_e4m3fn).float()
            s = torch.matmul(qh, keys.t()).relu_()
            logits.addcmul_(s, w[r0:r1, h : h + 1])
            del s
        logits.mul_(k_sc)
        starts = cu_seqlen_ks[r0:r1].long().view(-1, 1)
        ends = cu_seqlen_ke[r0:r1].long().view(-1, 1)
        cols = starts + arange
        valid = cols < ends
        gathered = torch.gather(logits, 1, cols.clamp_(max=num_keys - 1))
        out[r0:r1] = gathered.masked_fill_(~valid, _NEG_INF)
        del logits, cols, valid, gathered
    return out.to(logits_dtype)


def paged_mqa_logits(
    q: tuple[torch.Tensor, torch.Tensor | None],
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
    logits_dtype: torch.dtype = torch.float32,
    indices: torch.Tensor | None = None,
) -> torch.Tensor:
    q_vals, q_scale = q
    if q_scale is not None:
        raise NotImplementedError("Ampere paged MQA logits take FP8 Q only")
    if indices is not None:
        raise NotImplementedError("Ampere paged MQA logits have no varlen form")
    batch, next_n, num_heads, head_dim = q_vals.shape
    num_blocks, block_size = kv_cache.shape[0], kv_cache.shape[1]
    # A page holds its block_size keys of head_dim bytes, then their FP32
    # scales; the [blocks, block_size, 1, head_dim + 4] shape is only a view.
    flat = kv_cache.reshape(num_blocks, -1)
    width = block_tables.shape[1] * block_size
    pages = flat[block_tables.long()]  # [batch, blocks, page bytes]
    split = block_size * head_dim
    keys = pages[..., :split].contiguous().view(torch.float8_e4m3fn)
    keys = keys.reshape(batch, width, head_dim).float()
    scales = pages[..., split:].contiguous().view(torch.float32)
    scales = scales.reshape(batch, 1, width)
    qb = q_vals.view(torch.float8_e4m3fn).float()
    qb = qb.reshape(batch, next_n * num_heads, head_dim)
    s = torch.matmul(qb, keys.transpose(1, 2)).relu_()
    s = s.view(batch, next_n, num_heads, width)
    w = weights.float().reshape(batch, next_n, num_heads, 1)
    logits = (s * w).sum(dim=2) * scales  # [batch, next_n, width]
    lens = context_lens.reshape(batch, -1).long()
    if lens.shape[1] != next_n:
        lens = lens[:, -1:] - next_n + 1 + torch.arange(
            next_n, device=lens.device
        ).view(1, -1)
    pos = torch.arange(width, device=q_vals.device).view(1, 1, -1)
    logits.masked_fill_(pos >= lens.unsqueeze(-1), _NEG_INF)
    logits = logits.reshape(batch * next_n, width)
    if width >= max_model_len:
        out = logits[:, :max_model_len]
    else:
        out = torch.full(
            (batch * next_n, max_model_len),
            _NEG_INF,
            dtype=torch.float32,
            device=q_vals.device,
        )
        out[:, :width] = logits
    return out.to(logits_dtype).contiguous()


def use_torch_topk() -> bool:
    import os

    return os.environ.get("ML5_AMPERE_TORCH_TOPK", "0") == "1"


def topk_rows(
    logits: torch.Tensor,
    row_starts: torch.Tensor | None,
    row_ends: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_tokens: int,
) -> None:
    """Row top-k over `logits[r, start:end]`, indices relative to the start,
    -1 where a row has fewer than `topk_tokens` keys."""
    num_rows, width = logits.shape
    if num_rows == 0:
        return
    cols = torch.arange(width, device=logits.device).view(1, -1)
    ends = row_ends.long().view(-1, 1)
    if row_starts is None:
        starts = torch.zeros_like(ends)
    else:
        starts = row_starts.long().view(-1, 1)
    valid = (cols >= starts) & (cols < ends)
    masked = logits.float().masked_fill(~valid, _NEG_INF)
    k = min(topk_tokens, width)
    vals, idx = masked.topk(k, dim=1)
    idx = (idx - starts).masked_fill_(vals == _NEG_INF, -1).to(torch.int32)
    topk_indices[:num_rows, :k] = idx
    if k < topk_tokens:
        topk_indices[:num_rows, k:topk_tokens] = -1
