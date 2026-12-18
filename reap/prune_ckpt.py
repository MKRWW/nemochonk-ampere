"""Write a NemoChonk checkpoint with fewer routed experts per MoE layer (REAP).

Usage: python3 prune_ckpt.py <model dir> <stats[,stats...]> <keep> <out dir>

For every MoE layer the `keep` experts with the highest REAP saliency
(PRUNE_SCORE: mean, sum or geo of gate weight * expert output norm over the
tokens routed to the expert) stay, in their original order, renumbered
0..keep-1. The router gate rows and load-balancing biases are sliced the same
way. The MTP layer is pruned the same way when a statistics file covers it;
otherwise it and its params are left out and the checkpoint serves without
MTP speculation.
"""

import json
import os
import re
import shutil
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

model_dir, stats_path, keep, out_dir = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
os.makedirs(out_dir, exist_ok=True)

# vLLM numbers its decoder blocks differently from the checkpoint's megatron
# layer names; both list the MoE layers in the same order, so map by rank.
with open(os.path.join(model_dir, "consolidated.safetensors.index.json")) as f:
    ckpt_names = json.load(f)["weight_map"]
ckpt_moe = sorted({int(m.group(1)) for n in ckpt_names
                   if (m := re.match(r"^layers\.(\d+)\.experts\.", n))})
# Several statistics files (comma-separated, e.g. a mixed and a German-only
# calibration): each expert's score is its best saliency relative to the
# layer median across the files, so an expert important for one domain stays.
def _load_stats(path):
    """One statistics file, or several joined with '+' pooled into one
    (sums and counts added: the same as one calibration over all their data)."""
    parts = [torch.load(p, weights_only=True) for p in path.split("+")]
    pooled = parts[0]
    for other in parts[1:]:
        by_prefix = {e["prefix"]: e for e in other.values()}
        if set(by_prefix) != {e["prefix"] for e in pooled.values()}:
            raise SystemExit(f"cannot pool {path}: the files cover different layers")
        for e in pooled.values():
            o = by_prefix[e["prefix"]]
            for key in ("saliency_sum", "count", "gate_sum", "norm_sum"):
                e[key] = e[key] + o[key]
    return pooled


def layer_saliencies(path):
    stats = _load_stats(path)
    mtp = [e for e in stats.values() if not e["prefix"].startswith("language_model.")]
    mtp_sal.extend(_norm_sal(e) for e in mtp)
    entries = sorted((e for e in stats.values() if e["prefix"].startswith("language_model.")),
                     key=lambda e: int(re.search(r"layers\.(\d+)\.", e["prefix"] + ".").group(1)))
    if os.environ.get("PRUNE_MTP_ONLY") and path in os.environ["PRUNE_MTP_ONLY"].split(","):
        return None  # this file only supplies MTP statistics
    assert len(entries) == len(ckpt_moe), (len(entries), len(ckpt_moe))
    return [_norm_sal(e) for e in entries]


def _norm_sal(entry):
    # PRUNE_SCORE=mean (REAP: mean over routed tokens) or sum (total
    # contribution over the calibration data, favours frequent experts).
    # PRUNE_SCORE=geo: geometric mean of both, each relative to its median.
    count = entry["count"]
    mode = os.environ.get("PRUNE_SCORE", "mean")
    total = entry["saliency_sum"].clone()
    mean = torch.where(count > 0, entry["saliency_sum"] / count.clamp(min=1), 0.0)
    if mode == "geo":
        total = total / total.median().clamp(min=1e-12)
        mean = mean / mean.median().clamp(min=1e-12)
        return (total * mean).sqrt()
    sal = total if mode == "sum" else mean
    return sal / sal.median().clamp(min=1e-12)


mtp_sal: list = []

per_file = [s for p in stats_path.split(",") if (s := layer_saliencies(p)) is not None]
kept: dict[int, torch.Tensor] = {}
for i, layer in enumerate(ckpt_moe):
    saliency = torch.stack([f[i] for f in per_file]).max(dim=0).values
    order = torch.argsort(saliency, descending=True)
    kept[layer] = torch.sort(order[:keep]).values
# MTP layer: pruned with its own statistics when a calibration ran with MTP
# speculation, otherwise left out of the checkpoint.
mtp_kept = None
if mtp_sal:
    score = torch.stack(mtp_sal).max(dim=0).values
    mtp_kept = torch.sort(torch.argsort(score, descending=True)[:keep]).values
print(f"{len(kept)} MoE layers, keeping {keep} experts each; MTP {'pruned' if mtp_kept is not None else 'dropped'}")

with open(os.path.join(model_dir, "params.json")) as f:
    params = json.load(f)
num_experts = params["moe"]["num_experts"]
params["moe"]["num_experts"] = keep
if mtp_kept is None:
    params.pop("mtp", None)
with open(os.path.join(out_dir, "params.json"), "w") as f:
    json.dump(params, f, indent=2)
for name in os.listdir(model_dir):
    if name.endswith(".json") and name not in ("params.json", "consolidated.safetensors.index.json"):
        shutil.copy(os.path.join(model_dir, name), out_dir)

expert_re = re.compile(r"^(layers|mtp_layers)\.(\d+)\.experts\.(\d+)\.(.+)$")
remap = {("layers", layer): {int(e): i for i, e in enumerate(ids.tolist())}
         for layer, ids in kept.items()}
select = {("layers", layer): ids for layer, ids in kept.items()}
if mtp_kept is not None:
    remap[("mtp_layers", 0)] = {int(e): i for i, e in enumerate(mtp_kept.tolist())}
    select[("mtp_layers", 0)] = mtp_kept
weight_map = {}
shards = sorted(n for n in os.listdir(model_dir) if n.startswith("consolidated-") and n.endswith(".safetensors"))
for shard in shards:
    tensors = {}
    with safe_open(os.path.join(model_dir, shard), "pt") as f:
        metadata = f.metadata()
        for name in f.keys():
            if name.startswith("mtp") and mtp_kept is None:
                continue
            m = expert_re.match(name)
            if m:
                key = (m.group(1), int(m.group(2)))
                expert, rest = int(m.group(3)), m.group(4)
                new_id = remap[key].get(expert)
                if new_id is None:
                    continue
                tensors[f"{key[0]}.{key[1]}.experts.{new_id}.{rest}"] = f.get_tensor(name)
                continue
            t = f.get_tensor(name)
            m = re.match(r"^(layers|mtp_layers)\.(\d+)\.(gate\.weight|router_biases)$", name)
            if m:
                assert t.shape[0] == num_experts, (name, t.shape)
                t = t[select[(m.group(1), int(m.group(2)))]].contiguous()
            tensors[name] = t
    save_file(tensors, os.path.join(out_dir, shard), metadata=metadata)
    for name in tensors:
        weight_map[name] = shard
    print(shard, len(tensors), "tensors", flush=True)
    del tensors

with open(os.path.join(model_dir, "consolidated.safetensors.index.json")) as f:
    index = json.load(f)
index["weight_map"] = weight_map
index.get("metadata", {}).pop("total_size", None)
with open(os.path.join(out_dir, "consolidated.safetensors.index.json"), "w") as f:
    json.dump(index, f, indent=2)
torch.save({layer: ids for layer, ids in kept.items()} | ({"mtp": mtp_kept} if mtp_kept is not None else {}),
           os.path.join(out_dir, "kept_experts.pt"))
print("done", out_dir)
