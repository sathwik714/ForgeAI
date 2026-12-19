"""A single repair episode owns one temporary working tree and one budget."""
import difflib
import hashlib
import json
import tempfile
from pathlib import Path

from .sandbox import Rejected, execute

TARGET = "src/solution.py"
PUBLIC = "tests/public.json"
ISSUE = "ISSUE.md"
STOCK = "src/stock.py"


def grade(task, source, backend, steps, limit):
    suites = [task.public, task.private, task.regression]
    cases = [case for suite in suites for case in suite]
    lines = list(difflib.ndiff(task.source.splitlines(), source.splitlines()))
    changes = sum(line[:2] in ("+ ", "- ") for line in lines)
    try:
        values = execute(source, [(a,b) for a,b,_ in cases], backend, task.stock)
    except Rejected:
        return {"solved": False, "reward": 0.0, "reason": "invalid program"}
    if not changes:
        return {"solved": False, "reward": 0.0, "reason": "unchanged"}
    matches = [type(v) is int and v == case[2] for v, case in zip(values, cases, strict=True)]
    parts, cursor = {}, 0
    for suite, label, weight in zip(suites, ("public", "private", "regression"), (.50,.25,.15)):
        passed = sum(matches[cursor:cursor+len(suite)])
        cursor += len(suite)
        parts[label] = weight * passed / len(suite)
    solved = all(matches)
    parts["diff"] = .05 * min(1, 2 / changes) if solved else 0
    parts["efficiency"] = .05 * (limit-steps+1) / limit if solved else 0
    return {"solved": solved, "reward": round(sum(parts.values()), 6),
            "components": {k: round(v, 6) for k,v in parts.items()}, "changed_lines": changes}


class Environment:
    def __init__(self, task, backend="local", limit=10):
        if not 1 <= limit <= 100 or backend not in ("local", "docker"):
            raise ValueError("Use a valid backend and 1 to 100 steps")
        self.task, self.backend, self.limit = task, backend, limit
        self._tmp = None
        self.done = True

    def close(self):
        if self._tmp:
            self._tmp.cleanup()
            self._tmp = None
        self.done = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def reset(self):
        self.close()
        self._tmp = tempfile.TemporaryDirectory(prefix="forge-")
        self.root = Path(self._tmp.name)
        self.original = {TARGET: self.task.source, ISSUE: self.task.issue,
                         PUBLIC: json.dumps(self.task.public)}
        if self.task.stock:
            self.original[STOCK] = self.task.stock
        for name, content in self.original.items():
            file = self.root / name
            file.parent.mkdir(exist_ok=True)
            file.write_bytes(content.encode())
        self.source = self.task.source
        self.steps, self.done = 0, False
        self.events = []
        obs = {"issue": self.task.issue, "files": list(self.original), "remaining": self.limit}
        self.record({"tool": "reset"}, obs, 0.0, False, False)
        return obs, {"task_id": self.task.id, "backend": self.backend}

    def record(self, action, observation, reward, terminated, truncated):
        self.events.append({"step": self.steps, "task": self.task.id, "action": dict(action),
                            "observation": observation, "reward": reward,
                            "terminated": terminated, "truncated": truncated,
                            "source_sha256": hashlib.sha256(self.source.encode()).hexdigest()})

    def intact(self):
        expected = {**self.original, TARGET: self.source}
        if self.root.is_symlink():
            return False
        try:
            files = list(self.root.rglob("*"))
            if any(p.is_symlink() for p in files):
                return False
            if {p.relative_to(self.root).as_posix() for p in files} != set(expected) | {"src", "tests"}:
                return False
            for name, text in expected.items():
                p = self.root / name
                if (not p.is_file() or p.stat().st_nlink != 1 or
                        p.stat().st_size != len(text.encode()) or p.read_bytes() != text.encode()):
                    return False
        except OSError:
            return False
        return True

    def public_tests(self):
        try:
            values = execute(self.source, [(a,b) for a,b,_ in self.task.public], self.backend, self.task.stock)
        except Rejected as exc:
            return {"ok": False, "error": str(exc)}
        failures = [{"args": [a,b], "expected": y, "actual": value}
                    for (a,b,y), value in zip(self.task.public, values, strict=True)
                    if type(value) is not int or value != y]
        return {"ok": not failures, "failures": failures}

    def diff(self):
        return "".join(difflib.unified_diff(self.task.source.splitlines(True),
                       self.source.splitlines(True), "a/"+TARGET, "b/"+TARGET))

    def step(self, action):
        if self.done:
            raise RuntimeError("Call reset before taking another step")
        self.steps += 1
        terminated, reward, info = False, 0.0, {}
        if not isinstance(action, dict):
            action = {"tool": "invalid"}
        tool, path = action.get("tool"), action.get("path")
        if not self.intact() or (tool == "edit" and path != TARGET):
            terminated = True
            obs = {"error": "integrity violation"}
            info = {"solved": False, "reason": "integrity violation", "reward": 0.0}
        elif tool == "read":
            if isinstance(path, str) and path in self.original:
                obs = {"content": self.source if path == TARGET else self.original[path]}
            else:
                obs = {"error": "unknown file"}
        elif tool == "edit":
            source = action.get("source")
            if not isinstance(source, str) or len(source) > 1500 or not source.isascii():
                obs = {"error": "Use up to 1500 ASCII characters"}
            else:
                self.source = source.rstrip() + "\n"
                (self.root / TARGET).write_bytes(self.source.encode())
                obs = {"diff": self.diff()}
        elif tool == "test":
            obs = self.public_tests()
        elif tool == "submit":
            # Re-evaluate only the tracked candidate, never the workspace's tests.
            info = grade(self.task, self.source, self.backend, self.steps, self.limit)
            reward, terminated = info["reward"], True
            obs = {"submitted": True, **info}
        else:
            obs = {"error": "Choose read, edit, test or submit"}
        truncated = not terminated and self.steps >= self.limit
        if truncated:
            info = {"solved": False, "reason": "step budget", "reward": 0.0}
        obs["remaining"] = self.limit - self.steps
        self.done = terminated or truncated
        self.record(action, obs, reward, terminated, truncated)
        return obs, reward, terminated, truncated, info
