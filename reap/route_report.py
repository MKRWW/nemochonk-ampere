"""Summarize expert routing skew from route_stats dumps."""
import glob, sys
import torch

path = sorted(glob.glob(sys.argv[1] + "/route_*.pt"))[0]
data = torch.load(path, weights_only=True)
fracs = [0.25, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8]
rows = []
for layer in sorted(data):
    counts, mass = data[layer]
    total = counts.sum().item()
    order = torch.sort(counts, descending=True).values
    cum = torch.cumsum(order, 0) / total
    rows.append([cum[int(f * len(order)) - 1].item() for f in fracs] + [int((counts == 0).sum()), total])
print(f"file {path}, layers {len(rows)}, selections per layer ~{rows[0][-1]:.0f}")
print("share of selections covered by the hottest X% of experts (min / mean / max over layers)")
for i, f in enumerate(fracs):
    col = [r[i] for r in rows]
    print(f"  top {int(f*100):2d}%: {min(col):.3f} / {sum(col)/len(col):.3f} / {max(col):.3f}")
print("never used experts per layer: min/mean/max",
      min(r[len(fracs)] for r in rows), sum(r[len(fracs)] for r in rows) / len(rows), max(r[len(fracs)] for r in rows))
