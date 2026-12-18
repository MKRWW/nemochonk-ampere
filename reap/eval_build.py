"""Build a held-out evaluation prompt set disjoint from calib.jsonl.

Usage: python3 eval_build.py <raw dir> <calib.jsonl> <out file>
Mix: code, English chat, German chat, math, tool calls.
"""

import gzip
import json
import random
import sys

import pyarrow.parquet as pq

raw, calib, out = sys.argv[1], sys.argv[2], sys.argv[3]
rng = random.Random(1)
items = []
used = {json.loads(l)["messages"][0]["content"] for l in open(calib, encoding="utf-8")}


def add(messages, tools=None, source=""):
    if messages[0]["content"] in used:
        return
    item = {"messages": messages, "source": source}
    if tools:
        item["tools"] = tools
    items.append(item)


# Code: evol-codealpaca instructions.
with open(f"{raw}/code/train.jsonl", encoding="utf-8") as f:
    code = [json.loads(line)["instruction"] for line in f]
for text in rng.sample([c for c in code if 50 < len(c) < 3000], 60):
    add([{"role": "user", "content": text}], source="code")

# English chat: first user turn of UltraChat.
table = pq.read_table(f"{raw}/ultrachat/data/" + "test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet")
prompts = [p for p in table.column("prompt").to_pylist() if 30 < len(p) < 3000]
for text in rng.sample(prompts, 40):
    add([{"role": "user", "content": text}], source="chat_en")

# German chat: OpenAssistant root prompts in German.
german = []
with gzip.open(f"{raw}/oasst/2023-11-05_oasst2_ready.trees.jsonl.gz", "rt", encoding="utf-8") as f:
    for line in f:
        tree = json.loads(line)
        root = tree["prompt"]
        if root.get("lang") == "de" and 20 < len(root["text"]) < 3000:
            german.append(root["text"])
for text in rng.sample(german, min(60, len(german))):
    add([{"role": "user", "content": text}], source="chat_de")

# Math: GSM8K test questions.
table = pq.read_table(f"{raw}/gsm8k/main/test-00000-of-00001.parquet")
for text in rng.sample(table.column("question").to_pylist(), 40):
    add([{"role": "user", "content": text}], source="math")

# Tool calls: single-turn function-calling set, tools moved to the API field.
with open(f"{raw}/tools/func-calling-singleturn.json", encoding="utf-8") as f:
    convs = json.load(f)
tool_items = []
for conv in convs:
    turns = conv["conversations"]
    human = next((t["value"] for t in turns if t["from"] == "human"), "")
    tools = conv.get("tools")
    if not tools or not human:
        continue
    if isinstance(tools, str):
        try:
            tools = json.loads(tools)
        except json.JSONDecodeError:
            continue
    if isinstance(tools, dict):
        tools = [tools]
    tools = [t if "function" in t else {"type": "function", "function": t} for t in tools]
    if all(isinstance(t.get("function"), dict) and "name" in t["function"] for t in tools):
        tool_items.append((human, tools))
for human, tools in rng.sample(tool_items, min(30, len(tool_items))):
    add([{"role": "user", "content": human}], tools=tools, source="tools")

rng.shuffle(items)
with open(out, "w", encoding="utf-8") as f:
    for item in items:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
counts = {}
for item in items:
    counts[item["source"]] = counts.get(item["source"], 0) + 1
print(len(items), counts)
