"""Optional local LLM agent. Only typed environment actions are accepted."""
import json
import http.client
from .environment import TARGET
from .policy import skills

SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "tool": {"enum": ["read", "edit", "test", "submit"]},
        "path": {"type": "string"}, "source": {"type": "string"},
        "skill": {"type": "string"}},
    "required": ["tool"],
}


def chat(model, messages):
    client = http.client.HTTPConnection("127.0.0.1", 11434, timeout=120)
    payload = {"model": model, "stream": False, "messages": messages, "format": SCHEMA,
               "options": {"temperature": 0, "num_predict": 512}}
    try:
        client.request("POST", "/api/chat", json.dumps(payload), {"Content-Type":"application/json"})
        response = client.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Ollama HTTP {response.status}. Check your local model name.")
        return json.loads(response.read(65536))["message"]["content"]
    finally:
        client.close()


def run_llm(env, model, generate=chat):
    docs = skills()
    initial, _ = env.reset()
    system = """Repair the task using one JSON tool call per turn. No markdown.
Read src/solution.py then test, edit, test again and submit. Fix failures using feedback.
Use {"tool":"read","path":"src/solution.py"}, {"tool":"test"}, {"tool":"submit"} or
{"tool":"edit","path":"src/solution.py","source":"FULL FILE","skill":"skill name"}.
Allowed code is a single def solve(a, b) with a single return. Use small integers,
a, b, +, -, *, //, %, comparisons, conditional expressions. Return an int. No calls.
The final step is reserved for submission. Available skills follow.
""" + "\n".join(docs.values())
    if "src/stock.py" in initial["files"]:
        system += ("\nFor this task read src/stock.py as well. Keep from stock import clamp "
                   "and call clamp(value, limit) once. No other calls or imports.")
    messages = [{"role":"system","content":system}, {"role":"user","content":json.dumps(initial)}]
    while not env.done:
        if env.steps + 1 == env.limit:
            action = {"tool":"submit"}
        else:
            reply = generate(model, messages)
            try:
                obj = json.loads(reply)
            except (ValueError, RecursionError):
                obj = None
            action = {"tool":"invalid"}
            if isinstance(obj, dict) and isinstance(obj.get("tool"), str):
                action = {"tool":obj["tool"][:20]}
                if action["tool"] in ("read", "edit"):
                    action["path"] = obj.get("path", TARGET)
                if action["tool"] == "edit":
                    action["source"] = obj.get("source")
                    if isinstance(obj.get("skill"), str) and obj["skill"] in docs:
                        action["skill"] = obj["skill"]
        obs, _, _, _, info = env.step(action)
        messages.extend([{"role":"assistant","content":json.dumps(action)},
                         {"role":"user","content":json.dumps(obs)}])
    return info
