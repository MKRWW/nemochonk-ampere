"""Hot experts in VRAM, cold experts in pinned host memory (ML5 MoE layers).

Enabled with ML5_EXPERT_ORDER=<file> (a [layers, experts] int tensor: each MoE
layer's expert ids from hottest to coldest) and ML5_EXPERT_RESIDENT=<count>.

After the weights are processed, every MoE layer is renumbered so that its
experts run from hottest to coldest: the router gate rows and biases and every
expert tensor are permuted the same way, so the router emits the new ids and
nothing changes at run time. Each large expert tensor then moves into one
contiguous CUDA virtual address range whose first part (the first `resident`
experts, rounded up to the mapping granularity) is device memory and whose
rest is pinned host memory. The MoE kernel reads both through the same
pointer; a cold expert's rows cross PCIe only when a token routes to it.
"""

import os

import torch
from torch import nn

_MIN_SPLIT_BYTES = 8 << 20
_KEEP: list = []  # VMM handles and wrappers, alive for the process lifetime


def _check(result):
    err = result[0]
    if int(err) != 0:
        raise RuntimeError(f"CUDA driver call failed: {err}")
    return result[1] if len(result) == 2 else result[1:]


class _Cai:
    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
            "strides": None,
        }


def _hybrid_bytes(nbytes: int, device_bytes: int, device_index: int) -> torch.Tensor:
    """A uint8 CUDA tensor of `nbytes`; its first `device_bytes` (rounded up
    to the granularity) live in device memory, the rest in pinned host memory."""
    from cuda.bindings import driver as cu

    def prop(kind, loc_id):
        p = cu.CUmemAllocationProp()
        p.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        p.location.type = kind
        p.location.id = loc_id
        return p

    dev_prop = prop(cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE, device_index)
    host_prop = prop(cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_HOST, 0)
    flag = cu.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_RECOMMENDED
    gran = max(
        _check(cu.cuMemGetAllocationGranularity(dev_prop, flag)),
        _check(cu.cuMemGetAllocationGranularity(host_prop, flag)),
    )

    def up(x):
        return (x + gran - 1) // gran * gran

    total = up(nbytes)
    dev = min(up(device_bytes), total)
    host = total - dev
    base = _check(cu.cuMemAddressReserve(total, gran, 0, 0))
    access = cu.CUmemAccessDesc()
    access.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    access.location.id = device_index
    access.flags = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    offset = 0
    for size, p in ((dev, dev_prop), (host, host_prop)):
        if size == 0:
            continue
        handle = _check(cu.cuMemCreate(size, p, 0))
        _check(cu.cuMemMap(int(base) + offset, size, 0, handle, 0))
        _KEEP.append(handle)
        offset += size
    _check(cu.cuMemSetAccess(base, total, [access], 1))
    cai = _Cai(int(base), nbytes)
    _KEEP.append(cai)
    return torch.as_tensor(cai, device=f"cuda:{device_index}")


def _hybrid_like(src: torch.Tensor, perm: torch.Tensor, resident: int) -> torch.Tensor:
    num = src.shape[0]
    per_expert = src[0].numel() * src.element_size()
    raw = _hybrid_bytes(num * per_expert, resident * per_expert, src.device.index)
    out = raw.view(src.dtype).view(src.shape)
    step = 32
    for start in range(0, num, step):
        idx = perm[start : start + step].to(src.device)
        out[start : start + step].copy_(src.index_select(0, idx))
    return out


def apply(model: nn.Module) -> None:
    from vllm.models.mistral.mistral_large5.nvidia import mem_trace

    mem_trace.start()
    order_path = os.environ.get("ML5_EXPERT_ORDER")
    if not order_path:
        return
    from vllm.logger import init_logger

    logger = init_logger(__name__)
    resident = int(os.environ.get("ML5_EXPERT_RESIDENT", "0"))
    order = torch.load(order_path, weights_only=True)
    layers = [m for m in model.modules() if type(m).__name__ == "MistralLatentMoE"]
    num_experts = {m.gate.weight.shape[0] for m in layers}
    if layers and num_experts != {order.shape[1]}:
        logger.warning("expert cache: model has %s experts per layer, order has %d; "
                       "experts left in place (the order file fits another checkpoint)",
                       sorted(num_experts), order.shape[1])
        return
    if len(layers) != order.shape[0]:
        # Another model (e.g. the MTP drafter): its experts stay in VRAM.
        logger.info("expert cache: %d MoE layers, order has %d; left as is",
                    len(layers), order.shape[0])
        return
    moved = [0, 0]
    alloc_before = torch.cuda.memory_allocated()
    # Layers whose experts sit in device memory first: splitting them frees
    # VRAM before host-offloaded layers pull their hot experts in.
    def on_host(m):
        return any(getattr(p, "_vllm_is_uva_offloaded", False) for p in m.parameters())

    for i, moe in sorted(enumerate(layers), key=lambda t: on_host(t[1])):
        perm = order[i].long()
        num = perm.numel()
        dev = moe.gate.weight.device
        with torch.no_grad():
            moe.gate.weight.data = moe.gate.weight.data[perm.to(dev)].contiguous()
            if moe.router_biases is not None:
                b = moe.router_biases
                b.data = b.data[perm.to(b.device)].contiguous()
            for name, p in list(moe.experts.named_parameters()):
                if p.dim() == 0 or p.shape[0] != num:
                    continue
                nbytes = p.numel() * p.element_size()
                if i == 0:
                    logger.info(
                        "expert cache: %s %s %s contiguous=%s %.1f MiB",
                        name, tuple(p.shape), p.dtype, p.is_contiguous(), nbytes / 2**20,
                    )
                if nbytes >= _MIN_SPLIT_BYTES and resident < num:
                    new = _hybrid_like(p.data.contiguous(), perm, resident)
                    moved[0] += nbytes * (num - resident) // num
                else:
                    new = p.data[perm.to(p.device)].contiguous()
                moved[1] += nbytes
                p.data = new
                if hasattr(p, "_vllm_is_uva_offloaded"):
                    p._vllm_is_uva_offloaded = False
        torch.cuda.empty_cache()
    logger.info("expert cache: torch allocated %.2f -> %.2f GiB",
                alloc_before / 2**30, torch.cuda.memory_allocated() / 2**30)
    # The permutation copies above must not count as model activations.
    torch.cuda.reset_peak_memory_stats()
    logger.info(
        "expert cache: %d layers, %d of %d experts resident, %.2f GiB of %.2f GiB "
        "expert weights in host memory",
        len(layers), resident, order.shape[1], moved[0] / 2**30, moved[1] / 2**30,
    )
