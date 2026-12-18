"""Find what holds the warmup memory peak (ML5_MEM_TRACE=<dir>).

Installed next to expert_cache.py; expert_cache.apply() calls start(). Records
the CUDA allocator history from model load on and dumps a snapshot when vLLM
measures the transient warmup peak. analyze() replays the trace offline.
analyze() unpickles its input: only run it on snapshots you made yourself.
"""
import os
import pickle
import sys

import torch


def start():
    out = os.environ.get("ML5_MEM_TRACE")
    if not out:
        return
    torch.cuda.memory._record_memory_history(max_entries=500000)
    from vllm.v1.worker import extensible_kv_cache as ekv

    orig = ekv.ExtensibleKVCache.record_transient_peak

    def wrapped(self):
        os.makedirs(out, exist_ok=True)
        snap = torch.cuda.memory._snapshot()
        with open(os.path.join(out, f"snap_{os.getpid()}.pkl"), "wb") as f:
            pickle.dump(snap, f)
        return orig(self)

    ekv.ExtensibleKVCache.record_transient_peak = wrapped


def analyze(path, top=15):
    snap = pickle.load(open(path, "rb"))
    # Each TP worker sees every GPU; take the trace of the one it used.
    trace = max(snap["device_traces"], key=len)
    live, cur, peak, peak_i = {}, 0, 0, 0
    for i, ev in enumerate(trace):
        if ev["action"] == "alloc":
            live[ev["addr"]] = ev
            cur += ev["size"]
            if cur > peak:
                peak, peak_i = cur, i
        elif ev["action"] == "free_completed" and ev["addr"] in live:
            cur -= live.pop(ev["addr"])["size"]
    # Rebuild the live set at the peak, relative to the trace start.
    live, base = {}, 0
    for ev in trace[: peak_i + 1]:
        if ev["action"] == "alloc":
            live[ev["addr"]] = ev
        elif ev["action"] == "free_completed":
            live.pop(ev["addr"], None)
    print(f"trace events {len(trace)}, peak +{peak / 2**30:.2f} GiB at event {peak_i}, end +{cur / 2**30:.2f} GiB")
    groups = {}
    for ev in live.values():
        frames = [f"{os.path.basename(fr['filename'])}:{fr['line']}:{fr['name']}"
                  for fr in ev.get("frames", []) if "vllm" in fr["filename"] or "humming" in fr["filename"]][:4]
        key = " <- ".join(frames) or "?"
        g = groups.setdefault(key, [0, 0])
        g[0] += ev["size"]
        g[1] += 1
    for key, (size, n) in sorted(groups.items(), key=lambda kv: -kv[1][0])[:top]:
        print(f"{size / 2**20:9.1f} MiB  x{n:<4} {key}")


if __name__ == "__main__":
    analyze(sys.argv[1])
