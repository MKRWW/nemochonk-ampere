"""German-answer calibration set: the German prompts from calib.jsonl plus
English chat and code prompts with an instruction to answer in German.

Usage: python3 calib_de.py <raw dir> <calib.jsonl> <out file>
"""
import json
import random
import sys

import pyarrow.parquet as pq

raw, calib, out = sys.argv[1], sys.argv[2], sys.argv[3]
rng = random.Random(3)
items = [json.loads(l) for l in open(calib, encoding="utf-8")]
german = [i for i in items if i["source"] in ("chat_de", "mixed")]
table = pq.read_table(f"{raw}/ultrachat/data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet")
used = {i["messages"][0]["content"] for i in items}
prompts = [p for p in table.column("prompt").to_pylist() if 30 < len(p) < 2000 and p not in used]
code = [i for i in items if i["source"] == "code"]
out_items = list(german)
for text in rng.sample(prompts, 200):
    out_items.append({"source": "de_from_en", "messages": [
        {"role": "user", "content": text + "\n\nAntworte ausschließlich auf Deutsch."}]})
for item in rng.sample(code, 60):
    out_items.append({"source": "de_code", "messages": [
        {"role": "user", "content": item["messages"][0]["content"]
         + "\n\nErkläre deine Lösung auf Deutsch."}]})
rng.shuffle(out_items)
with open(out, "w", encoding="utf-8") as f:
    for item in out_items:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
print(len(out_items))
