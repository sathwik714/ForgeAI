"""A contextual bandit selects a single code edit from a small action space."""
import json
import math
import random
import re
from pathlib import Path

from .environment import Environment, TARGET, STOCK

# Each entry selects a skill and one implementation of that skill.
MOVES = {
    "add": ("arithmetic", "+"), "subtract": ("arithmetic", "-"),
    "multiply": ("arithmetic", "*"), "quotient": ("arithmetic", "//"),
    "remainder": ("arithmetic", "%"), "colon": ("declaration", ":"),
    "guard": ("division-guard", None), "inclusive": ("boundary", None),
}


def skills():
    result = {}
    for file in sorted(Path(__file__).with_name("skills").glob("*/SKILL.md")):
        content = file.read_text(encoding="utf8")
        if f"name: {file.parent.name}\n" not in content:
            raise ValueError(f"Skill name mismatch: {file}")
        result[file.parent.name] = content
    if not {s for s,_ in MOVES.values()} <= result.keys():
        raise ValueError("Missing built-in skill")
    return result


def patch(source, move):
    skill, op = MOVES[move]
    if skill == "arithmetic":
        return re.sub(r"a (?:[+*%-]|//) b", f"a {op} b", source, count=1)
    if move == "colon":
        return source.replace("def solve(a, b)\n", "def solve(a, b):\n")
    if move == "guard":
        return source.replace("a // b", "(a // b if b else 0)", 1)
    return source.replace("a > b", "a >= b").replace("a < b", "a <= b")


def features(issue, obs):
    words = set(re.findall("[a-z]+", issue.lower()))
    if "error" in obs:
        words.add("error:syntax")
    if any(f["actual"] == "ZeroDivisionError" for f in obs.get("failures", [])):
        words.add("error:division")
    return sorted(words | {"bias"})


class Policy:
    def __init__(self, weights=None):
        self.weights = weights or {}

    def probabilities(self, context):
        scores = [sum(self.weights.get(m, {}).get(w, 0.0) for w in context) for m in MOVES]
        peak = max(scores)
        exp = [math.exp(x - peak) for x in scores]
        return {m: v/sum(exp) for m,v in zip(MOVES, exp)}

    def update(self, context, chosen, reward, lr):
        probs = self.probabilities(context)
        for m,p in probs.items():
            row = self.weights.setdefault(m, {})
            delta = lr * reward * (int(m == chosen) - p)
            for key in context:
                row[key] = row.get(key, 0.0) + delta

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf8"))["weights"])


def run_agent(env, policy, attempts=3, force=None):
    """Only observations and issue text inform action selection."""
    available = skills()
    initial, _ = env.reset()
    source = env.step({"tool":"read", "path":TARGET})[0]["content"]
    if STOCK in initial["files"]:
        env.step({"tool":"read", "path":STOCK})
    diagnosis = env.step({"tool":"test"})[0]
    context = features(initial["issue"], diagnosis)
    probs = policy.probabilities(context)
    plans = [force] if force else sorted(MOVES, key=probs.get, reverse=True)
    tried = set()
    for move in plans:
        if len(tried) >= attempts or diagnosis.get("ok") or env.steps + 3 > env.limit:
            break
        candidate = patch(source, move)
        if not force and (candidate == source or candidate in tried):
            continue
        tried.add(candidate)
        skill = MOVES[move][0]
        if skill not in available:
            raise ValueError("Unavailable skill")
        env.step({"tool":"edit", "path":TARGET, "source":candidate, "move":move, "skill":skill})
        diagnosis = env.step({"tool":"test"})[0]
    return env.step({"tool":"submit"})[-1], context


def table(tasks):
    """Cache deterministic one-edit rollouts, equivalent to sampling them on demand."""
    rows = []
    for task in tasks:
        outcomes = {}
        for move in MOVES:
            with Environment(task) as env:
                result, context = run_agent(env, Policy(), force=move)
                outcomes[move] = result
        rows.append((context, outcomes))
    return rows


def fit(rows, partial_weight, seed, epochs):
    """Inner loop. REINFORCE on one-step episodes with a moving baseline."""
    rng = random.Random(seed)
    policy, baseline, curve = Policy(), 0.0, []
    order = list(rows)
    for _ in range(epochs):
        rng.shuffle(order)
        successes = 0
        for context, outcomes in order:
            probs = policy.probabilities(context)
            move = rng.choices(list(probs), weights=list(probs.values()))[0]
            result = outcomes[move]
            reward = result["reward"] * (1 if result["solved"] else partial_weight)
            successes += int(result["solved"])
            policy.update(context, move, reward - baseline, .08)
            baseline += .05 * (reward - baseline)
        curve.append(round(successes / len(rows), 4))
    return policy, curve


def tune(train_tasks, validation_tasks, seed=42, epochs=25):
    """Outer grid search. Fixed validation objective, never a training reward."""
    training, validation = list(train_tasks), list(validation_tasks)
    if epochs < 1 or not training or not validation:
        raise ValueError("Need training, validation and at least one epoch")
    if any(t.split != "train" for t in training) or any(t.split != "validation" for t in validation):
        raise ValueError("Split mismatch")
    if {t.source for t in training} & {t.source for t in validation}:
        raise ValueError("Duplicate source across splits")
    rows = table(training)
    val = table(validation)
    trials, policies = [], []
    for weight in (0.0, 0.25, 0.5, 1.0):
        model, curve = fit(rows, weight, seed, epochs)
        scores = []
        for context, outcomes in val:
            probs = model.probabilities(context)
            scores.append(sum(probs[m] for m in MOVES if outcomes[m]["solved"]))
        trials.append({"partial_weight": weight, "validation_expected_success": sum(scores)/len(scores),
                       "training_sample_success": curve})
        policies.append(model)
    best = max(range(len(trials)), key=lambda i: trials[i]["validation_expected_success"])
    return policies[best], {"seed": seed, "epochs": epochs, "trials": trials, "selected": best}
