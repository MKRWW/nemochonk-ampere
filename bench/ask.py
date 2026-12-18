import json, os, sys, time, urllib.request
prompt = open(sys.argv[1][1:]).read() if sys.argv[1].startswith("@") else sys.argv[1]; maxt = int(sys.argv[2]) if len(sys.argv) > 2 else 200
body = {"model": "nemochonk-nano", "messages": [{"role": "user", "content": prompt}], "max_tokens": maxt, "temperature": 0}
t = time.time()
r = json.load(urllib.request.urlopen(urllib.request.Request(os.environ.get("BASE_URL", "http://127.0.0.1:8000") + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900))
dt = time.time() - t
m = r["choices"][0]["message"]; u = r["usage"]
print("REASONING:", (m.get("reasoning_content") or m.get("reasoning") or "")[:1500])
print("CONTENT:", m.get("content"))
print("USAGE:", u, "secs %.1f" % dt, "tok/s %.2f" % (u["completion_tokens"] / dt))
