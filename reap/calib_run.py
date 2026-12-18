"""Send calib.jsonl to the local server with N workers; keep the answers.

Usage: python3 calib_run.py <calib.jsonl> <answers.jsonl> <workers> <max_tokens>
"""
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

src, dst, workers, max_tokens = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
items = [json.loads(line) for line in open(src, encoding="utf-8")]


def ask(item):
    body = {"model": "nemochonk-nano", "messages": item["messages"],
            "max_tokens": max_tokens, "temperature": 0.7}
    if "tools" in item:
        body["tools"] = item["tools"]
    req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        r = json.load(urllib.request.urlopen(req, timeout=7200))
    except Exception as e:  # keep going; report at the end
        return {"source": item["source"], "error": str(e)[:300]}
    msg = r["choices"][0]["message"]
    return {"source": item["source"], "messages": item["messages"],
            "reasoning": msg.get("reasoning") or msg.get("reasoning_content"),
            "content": msg.get("content"), "tool_calls": msg.get("tool_calls"),
            "usage": r["usage"]}


t = time.time()
done = errors = ptok = ctok = 0
with open(dst, "w", encoding="utf-8") as out, ThreadPoolExecutor(workers) as ex:
    for res in ex.map(ask, items):
        out.write(json.dumps(res, ensure_ascii=False) + "\n")
        out.flush()
        done += 1
        if "error" in res:
            errors += 1
        else:
            ptok += res["usage"]["prompt_tokens"]
            ctok += res["usage"]["completion_tokens"]
        if done % 50 == 0 or done == len(items):
            print(f"{done}/{len(items)} errors {errors} prompt {ptok} completion {ctok} "
                  f"secs {time.time() - t:.0f}", flush=True)
