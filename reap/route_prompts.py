"""Send a mixed prompt set (code, German, English, math, tools) with 4 workers."""
import json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

PROMPTS = [
    "Schreibe eine Python-Klasse für einen LRU-Cache mit Typannotationen und Tests.",
    "Implement a thread-safe ring buffer in C++17 with a short usage example.",
    "Erkläre in drei Absätzen, wie ein Wärmepumpen-Heizkreis funktioniert.",
    "Write a bash script that rotates log files older than 7 days and compresses them.",
    "Was sind die Unterschiede zwischen TCP und QUIC? Antworte strukturiert.",
    "Solve: A train leaves at 9:40 with 84 km/h, another at 10:10 with 102 km/h on the same track. When does the second catch up?",
    "Refaktoriere diesen Code und erkläre warum: def f(l):\n  r=[]\n  for i in range(len(l)):\n    if l[i]%2==0: r.append(l[i]*l[i])\n  return r",
    "Write a TypeScript React component for a debounced search field with loading state.",
    "Fasse die Geschichte der Hanse in etwa 200 Wörtern zusammen.",
    "Give me a SQL query that finds the top 3 customers by revenue per month in PostgreSQL, with window functions.",
    "Schreibe eine freundliche E-Mail an einen Vermieter wegen einer defekten Heizung.",
    "Explain the difference between Rust's Box, Rc and Arc with code examples.",
    "Wie berechne ich die Standardabweichung von Hand? Zeige ein Beispiel mit fünf Zahlen.",
    "Write a Dockerfile for a FastAPI app with a multi-stage build and a non-root user.",
    "Erstelle einen JSON-Tool-Call für eine Funktion get_weather(city, unit) für Berlin in Celsius und erkläre das Schema.",
    "Prove that the square root of 2 is irrational.",
    "Schreibe ein Gedicht über einen Synthesizer in einer verregneten Nacht.",
    "Debug this Go code: func main() { ch := make(chan int); ch <- 1; fmt.Println(<-ch) }",
    "Erkläre Gradientenabstieg für Einsteiger mit einer Analogie.",
    "Write unit tests with pytest for a function that parses ISO 8601 durations.",
    "Welche Vor- und Nachteile hat Kubernetes für ein kleines Team mit drei Diensten?",
    "Translate into English and keep the tone: 'Wir freuen uns, Ihnen mitteilen zu können, dass Ihr Antrag bewilligt wurde.'",
    "Implement Dijkstra's algorithm in Java with a priority queue.",
    "Plane eine Woche Abendessen für eine vierköpfige Familie, vegetarisch, mit Einkaufsliste.",
]

def ask(p):
    body = {"model": "nemochonk-nano", "messages": [{"role": "user", "content": p}], "max_tokens": int(sys.argv[1]), "temperature": 0.7}
    req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=3600))
    return r["usage"]["prompt_tokens"], r["usage"]["completion_tokens"]

if __name__ == "__main__":
  t = time.time()
  with ThreadPoolExecutor(4) as ex:
    res = list(ex.map(ask, PROMPTS))
  print("prompt", sum(a for a, _ in res), "completion", sum(b for _, b in res), "secs %.0f" % (time.time() - t))
