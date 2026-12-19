import json
import tempfile
import unittest
from pathlib import Path

from forgerl.__main__ import episode, replay
from forgerl.environment import Environment
from forgerl.ollama import run_llm
from forgerl.policy import Policy, run_agent, tune, skills
from forgerl.tasks import Task, suite


class LearningTests(unittest.TestCase):
    def test_policy_update(self):
        p = Policy()
        before = p.probabilities(["word"])["add"]
        p.update(["word"], "add", 1, .2)
        after = p.probabilities(["word"])
        self.assertGreater(after["add"], before)
        self.assertAlmostEqual(sum(after.values()), 1)

    def test_bilevel_and_split(self):
        train, val = list(suite("train"))[:4], list(suite("validation"))[:3]
        p, stats = tune(train, val, seed=20, epochs=5)
        self.assertEqual(p.weights, tune(train, val, seed=20, epochs=5)[0].weights)
        scores = [trial["validation_expected_success"] for trial in stats["trials"]]
        self.assertEqual(scores[stats["selected"]], max(scores))
        with self.assertRaises(ValueError):
            tune(train, suite("test"))

    def test_skill_selection(self):
        self.assertEqual(len(skills()), 4)
        with Environment(Task.load("examples/custom.json")) as env:
            info, _ = run_agent(env, Policy())
            self.assertTrue(info["solved"])
            self.assertEqual([e["action"]["move"] for e in env.events if "move" in e["action"]],
                             ["subtract", "multiply"])

    def test_model_loop(self):
        responses = iter(["oops", '{"tool":"read"}', '{"tool":"test"}',
                          '{"tool":"edit","source":"def solve(a,b): return a*b+12"}',
                          '{"tool":"test"}', '{"tool":"submit"}'])
        def fake_model(name, messages):
            self.assertNotIn("[17, 2", json.dumps(messages))
            return next(responses)
        with Environment(Task.load("examples/custom.json")) as env:
            self.assertTrue(run_llm(env, "mock", fake_model)["solved"])
            self.assertEqual(env.steps, 6)

    def test_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = Task.load("examples/custom.json")
            folder = Path(tmp)
            episode(task, Policy(), 3, "local", folder)
            trace = folder / "trajectory.jsonl"
            replay(task, trace, "local")
            rows = trace.read_text().splitlines()
            event = json.loads(rows[-1])
            event["reward"] = 0
            rows[-1] = json.dumps(event)
            trace.write_text("\n".join(rows))
            with self.assertRaises(ValueError):
                replay(task, trace, "local")
