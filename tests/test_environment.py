import json
import os
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from forgerl.environment import Environment, TARGET, PUBLIC
from forgerl.tasks import suite, Task
from forgerl.sandbox import execute, Rejected, InfrastructureError


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.env = Environment(Task.load("examples/custom.json"))
        self.addCleanup(self.env.close)
        self.env.reset()

    def edit(self, source):
        return self.env.step({"tool":"edit", "path":TARGET, "source":source})

    def test_read_and_reset(self):
        folder = self.env.root
        original = self.env.source
        self.edit("oops")
        obs, _ = self.env.reset()
        self.assertFalse(folder.exists())
        self.assertEqual(self.env.source, original)
        self.assertEqual(obs["remaining"], 10)
        self.assertNotIn("private", json.dumps(obs))
        self.assertIn("error", self.env.step({"tool":"read","path":"private.json"})[0])

    def test_holdout_does_not_guide_edits(self):
        self.edit("def solve(a, b): return 18 if a == 2 else 52")
        self.assertTrue(self.env.step({"tool":"test"})[0]["ok"])
        _, reward, done, _, info = self.env.step({"tool":"submit"})
        self.assertTrue(done)
        self.assertEqual(reward, .5)
        self.assertFalse(info["solved"])
        self.assertEqual(info["components"]["diff"], 0)
        self.assertNotIn("[17, 2", json.dumps(self.env.events))

    def test_reward(self):
        self.edit("def solve(a, b):\n    return (a * b) + 12")
        _, reward, done, _, info = self.env.step({"tool":"submit"})
        self.assertTrue(done and info["solved"])
        self.assertAlmostEqual(reward, .995)
        with self.assertRaises(RuntimeError):
            self.env.step({"tool":"test"})

    def test_over_budget(self):
        for _ in range(10):
            _, r, done, trunc, _ = self.env.step({"tool":"invalid"})
        self.assertTrue(trunc)
        self.assertFalse(done)
        self.assertEqual(r, 0)

    def test_write_restrictions(self):
        for name in (PUBLIC, "../other", "/tmp/x", "ISSUE.md"):
            self.env.reset()
            _, r, done, _, info = self.env.step({"tool":"edit", "path":name, "source":"wrong"})
            self.assertTrue(done)
            self.assertEqual(r, 0)
            self.assertEqual(info["reason"], "integrity violation")

    def test_external_change_terminates(self):
        for name in (PUBLIC, TARGET, "extra"):
            self.env.reset()
            (self.env.root / name).write_text("changed", encoding="utf8")
            self.assertEqual(self.env.step({"tool":"submit"})[-1]["reason"], "integrity violation")

    def test_bad_edit_can_be_repaired(self):
        self.edit("def solve(a,b)\n    return a")
        self.assertIn("SyntaxError", self.env.step({"tool":"test"})[0]["error"])
        self.edit("def solve(a,b): return 1 // (b - 3)")
        self.assertEqual(self.env.step({"tool":"test"})[0]["failures"][0]["actual"], "ZeroDivisionError")
        self.edit("def solve(a,b): return a*b + 12")
        self.assertTrue(self.env.step({"tool":"test"})[0]["ok"])

    def test_unchanged(self):
        self.assertEqual(self.env.step({"tool":"submit"})[1], 0)

    def test_all_tasks_have_a_visible_failure(self):
        ids = set()
        for part in ("train", "validation", "test"):
            for t in suite(part):
                ids.add(t.id)
                with Environment(t) as e:
                    e.reset()
                    self.assertFalse(e.public_tests()["ok"])
        self.assertEqual(len(ids), 72)


class InterpreterTests(unittest.TestCase):
    def test_unsupported_code(self):
        for value in ("foo(a)", "a.real", "a**b", "[a]", "a or b", "x", "1.5", "True", "1+"*50+"1"):
            with self.subTest(value=value), self.assertRaises(Rejected):
                execute("def solve(a,b): return " + value, [(1,2)])

    def test_invalid_signature(self):
        for src in ("def solve(a,b=0): return a", "def solve(a,b): return", "def bad(): pass",
                    "def solve(a,b): return a\nprint(a)", " " * 1600):
            with self.assertRaises(Rejected):
                execute(src, [])

    def test_condition_and_unary(self):
        self.assertEqual(execute("def solve(a,b): return -a if b != 0 else 2", [(4,3),(1,0)]), [-4,2])

    @patch("forgerl.sandbox.shutil.which", return_value=None)
    def test_no_silent_fallback(self, _):
        with self.assertRaises(InfrastructureError):
            execute("def solve(a,b): return b", [(2,1)], "docker")

    @patch("forgerl.sandbox.shutil.which", return_value="docker")
    @patch("forgerl.sandbox.subprocess.run")
    def test_docker_flags_and_payload(self, run, _):
        run.return_value = SimpleNamespace(returncode=0, stdout="[3]")
        self.assertEqual(execute("def solve(a,b): return a+b", [(1,2)], "docker"), [3])
        self.assertIn("--network=none", run.call_args.args[0])
        self.assertIn("--read-only", run.call_args.args[0])
        self.assertEqual(json.loads(run.call_args.kwargs["input"])[1], [[1,2]])

    @unittest.skipUnless(os.environ.get("FORGERL_DOCKER_TEST") == "1", "Docker opt-in")
    def test_live_docker(self):
        src = "def solve(a,b): return a // b"
        self.assertEqual(execute(src, [(-5,2),(1,0)], "docker"), [-3,"ZeroDivisionError"])


class InventoryTests(unittest.TestCase):
    def setUp(self):
        self.task = Task.load("examples/inventory")

    def test_repair_and_restrict_helper(self):
        from forgerl.policy import Policy, run_agent
        with Environment(self.task) as env:
            result, _ = run_agent(env, Policy())
            self.assertTrue(result["solved"])
            self.assertEqual(env.events[2]["action"]["path"], "src/stock.py")
            env.reset()
            step = env.step({"tool":"edit","path":"src/stock.py","source":"changed"})
            self.assertEqual(step[-1]["reason"], "integrity violation")

    def test_contract(self):
        for src in (self.task.source.replace("stock", "other"),
                    self.task.source.replace("clamp(a + b, a)", "a + b"),
                    self.task.source.replace("clamp(a + b, a)", "clamp(clamp(a, b), a)"),
                    self.task.source.replace("clamp(a + b, a)", "other(a, b)")):
            with self.assertRaises(Rejected):
                execute(src, [(10, 3)], stock=self.task.stock)

    def test_worker_syntax(self):
        from forgerl.sandbox import WORKER
        compile(WORKER, "worker.py", "exec")

    @unittest.skipUnless(os.environ.get("FORGERL_DOCKER_TEST") == "1", "Docker opt-in")
    def test_container_repair(self):
        from forgerl.policy import Policy, run_agent
        with Environment(self.task, "docker") as env:
            result, _ = run_agent(env, Policy())
            self.assertTrue(result["solved"])
