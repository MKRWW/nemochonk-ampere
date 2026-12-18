"""Teacher-forced NLL of reference answers under the served model.

Usage: python3 eval_nll.py <answers.jsonl> <out.json> [workers]
Reference answers come from calib_run.py (original model). For each item the
assistant answer (content and tool calls, no reasoning) is appended and scored
with prompt_logprobs; the first answer token is skipped (the model expects its
reasoning block there). Reports mean NLL and top-1 rate per source.
"""
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

src, dst = sys.argv[1], sys.argv[2]
workers = int(sys.argv[3]) if len(sys.argv) > 3 else 16
items = [json.loads(line) for line in open(src, encoding="utf-8")]
items = [i for i in items if "error" not in i and (i.get("content") or i.get("tool_calls"))]


def post(body):
    req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=3600))


def score(item):
    answer = {"role": "assistant", "content": item.get("content") or ""}
    if item.get("tool_calls"):
        answer["tool_calls"] = item["tool_calls"]
    body = {"model": "nemochonk-nano", "messages": item["messages"] + [answer],
            "max_tokens": 1, "prompt_logprobs": 0,
            "continue_final_message": True, "add_generation_prompt": False}
    if item.get("tools"):
        body["tools"] = item["tools"]
    try:
        pl = post(body)["prompt_logprobs"]
        toks = [list(x.values())[0] for x in pl if x]
        start = max(i for i, t in enumerate(toks) if t["decoded_token"] == "[/INST]") + 2
    except Exception as e:
        return item["source"], None, str(e)[:200]
    tail = toks[start:]
    return item["source"], [(t["logprob"], t["rank"] == 1) for t in tail], None


with ThreadPoolExecutor(workers) as ex:
    results = list(ex.map(score, items))
per = {}
errors = 0
for source, toks, err in results:
    if toks is None:
        errors += 1
        continue
    for key in (source, "all"):
        s = per.setdefault(key, [0.0, 0, 0, 0])
        s[0] += -sum(lp for lp, _ in toks)
        s[1] += len(toks)
        s[2] += sum(top for _, top in toks)
        s[3] += 1
report = {k: {"nll": v[0] / v[1], "top1": v[2] / v[1], "tokens": v[1], "items": v[3]}
          for k, v in sorted(per.items())}
report["errors"] = errors
json.dump(report, open(dst, "w"), indent=1)
for k, v in report.items():
    print(k, v)
