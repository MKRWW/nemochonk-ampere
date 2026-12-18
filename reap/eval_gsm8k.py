"""GSM8K accuracy on test questions not used for calibration.

Usage: python3 eval_gsm8k.py <gsm8k test parquet> <calib.jsonl> <n> <out.json>
"""
import json
import random
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pyarrow.parquet as pq

path, calib, n, dst = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
used = {json.loads(l)["messages"][0]["content"] for l in open(calib, encoding="utf-8")}
t = pq.read_table(path)
rows = [(q, a) for q, a in zip(t.column("question").to_pylist(), t.column("answer").to_pylist())
        if q not in used]
rows = random.Random(2).sample(rows, n)


def ask(row):
    q, a = row
    gold = a.split("####")[-1].strip().replace(",", "")
    body = {"model": "nemochonk-nano", "temperature": 0, "max_tokens": 6144,
            "messages": [{"role": "user", "content": q + "\nEnd your answer with a final line 'Answer: <number>'."}]}
    req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        content = json.load(urllib.request.urlopen(req, timeout=3600))["choices"][0]["message"]["content"] or ""
    except Exception:
        return False, gold, None
    m = re.findall(r"Answer:\s*\**\s*\$?(-?[\d,]*\.?\d+)", content)
    pred = m[-1].replace(",", "") if m else None
    try:
        ok = pred is not None and abs(float(pred) - float(gold)) < 1e-6
    except ValueError:
        ok = False
    return ok, gold, pred


with ThreadPoolExecutor(32) as ex:
    res = list(ex.map(ask, rows))
acc = sum(r[0] for r in res) / len(res)
missing = sum(r[2] is None for r in res)
json.dump({"accuracy": acc, "n": len(res), "no_answer": missing}, open(dst, "w"))
print("gsm8k accuracy", acc, "n", len(res), "no_answer", missing)
