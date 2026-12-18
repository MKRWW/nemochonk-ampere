"""Held-out German-answer evaluation set: English chat prompts with an
instruction to answer in German, disjoint from the calibration and
evaluation sets.

Usage: python3 eval_de.py <raw dir> <out file> <used.jsonl> [<used.jsonl> ...]
(e.g. calib.jsonl calib_de.jsonl eval.jsonl as the used sets)
"""
import json
import random
import sys

import pyarrow.parquet as pq

SUFFIX = "\n\nAntworte ausschließlich auf Deutsch."

raw, out, used_files = sys.argv[1], sys.argv[2], sys.argv[3:]
used = set()
for path in used_files:
    with open(path, encoding="utf-8") as f:
        for line in f:
            used.add(json.loads(line)["messages"][0]["content"].split(SUFFIX)[0])
table = pq.read_table(f"{raw}/ultrachat/data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet")
prompts = [p for p in table.column("prompt").to_pylist() if 30 < len(p) < 2000 and p not in used]
rng = random.Random(4)
with open(out, "w", encoding="utf-8") as f:
    for p in rng.sample(prompts, 60):
        item = {"source": "de_from_en", "messages": [{"role": "user", "content": p + SUFFIX}]}
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
print(60)
