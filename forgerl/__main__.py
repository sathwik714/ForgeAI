"""Train, compare, inspect or replay repair episodes."""
import argparse
import json
import sys
from pathlib import Path

from .environment import Environment
from .ollama import run_llm
from .policy import Policy, run_agent, tune
from .tasks import Task, suite


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf8")


def train(args):
    model, report = tune(suite("train"), suite("validation"), args.seed, args.epochs)
    save(args.out / "training.json", report)
    save(args.out / "policy.json", {"weights":model.weights, "seed":args.seed, "epochs":args.epochs})
    print("Validation expected one-move success")
    for i, trial in enumerate(report["trials"]):
        print("*" if i == report["selected"] else " ",
              f"partial weight {trial['partial_weight']:4.2f}    {trial['validation_expected_success']:.1%}")
    return model


def episode(task, model, attempts, backend, folder, llm=None):
    folder.mkdir(parents=True, exist_ok=True)
    with Environment(task, backend) as env:
        info = run_llm(env, llm) if llm else run_agent(env, model, attempts)[0]
        trace = folder / "trajectory.jsonl"
        trace.write_text("".join(json.dumps(e)+"\n" for e in env.events), encoding="utf8")
        (folder / "change.diff").write_text(env.diff(), encoding="utf8", newline="\n")
        result = {"task":task.id, "backend":backend, "steps":env.steps,
                  "edits":sum(e["action"]["tool"]=="edit" for e in env.events),
                  "model":llm or "bandit", **info}
        save(folder / "result.json", result)
        return result


def benchmark(args, model):
    summaries = []
    for label, policy in [("fixed", Policy()), ("learned", model)]:
        for budget in (1,3):
            name = f"{label}-{budget}"
            runs = [episode(task, policy, budget, args.backend, args.out / name / task.id)
                    for task in suite("test")]
            solved = sum(r["solved"] for r in runs)
            mean = sum(r["reward"] for r in runs)/len(runs)
            print(f"{name:12} {solved:2}/{len(runs)} solved   mean reward {mean:.3f}")
            summaries.append({"agent":label, "edit_budget":budget, "solved":solved,
                              "total":len(runs), "mean_reward":round(mean,6),
                              "failed":[r["task"] for r in runs if not r["solved"]]})
    save(args.out / "summary.json", summaries)


def replay(task, path, backend):
    rows = [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]
    with Environment(task, backend) as env:
        env.reset()
        if not rows or rows[0] != env.events[0]:
            raise ValueError("Initial state mismatch")
        for row in rows[1:]:
            env.step(row["action"])
            if env.events[-1] != row:
                raise ValueError(f"Replay mismatch at step {env.steps}")
        if not env.done:
            raise ValueError("Incomplete trace")
        print(f"Reproduced {env.steps} steps, reward {rows[-1]['reward']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd in ("demo","train","evaluate","run","replay","list"):
        p = sub.add_parser(cmd)
        if cmd in ("demo","train"):
            p.add_argument("--seed", type=int, default=42)
            p.add_argument("--epochs", type=int, default=25)
        if cmd in ("demo","evaluate","run","replay"):
            p.add_argument("--backend", choices=["local","docker"], default="local")
        if cmd in ("run","replay"):
            target = p.add_mutually_exclusive_group()
            target.add_argument("--task", default="test-guard-7")
            target.add_argument("--fixture", type=Path)
        if cmd in ("evaluate","run"):
            choices = p.add_mutually_exclusive_group() if cmd == "run" else p
            choices.add_argument("--policy", type=Path, required=cmd=="evaluate")
            if cmd == "run":
                choices.add_argument("--ollama", metavar="MODEL")
                p.add_argument("--attempts", type=int, choices=[1,2,3], default=3)
        if cmd == "replay":
            p.add_argument("trace", type=Path)
        if cmd not in ("replay","list"):
            p.add_argument("--out", type=Path, default=Path("runs") / cmd)
    args = parser.parse_args()
    try:
        if hasattr(args, "out"):
            args.out.mkdir(exist_ok=True, parents=True)
        if args.command in ("train","demo"):
            model = train(args)
            if args.command == "demo":
                benchmark(args, model)
        elif args.command == "evaluate":
            benchmark(args, Policy.load(args.policy))
        else:
            tasks = {t.id:t for part in ("train","validation","test") for t in suite(part)}
            if args.command == "list":
                for task in tasks.values():
                    print(f"{task.id:25} {task.issue}")
                return
            task = Task.load(args.fixture) if args.fixture else tasks[args.task]
            if args.command == "replay":
                replay(task, args.trace, args.backend)
                return
            policy = Policy.load(args.policy) if args.policy else Policy()
            result = episode(task, policy, args.attempts, args.backend, args.out, args.ollama)
            print((args.out / "change.diff").read_text(encoding="utf8"))
            print(json.dumps(result, indent=2))
        print("Saved to", args.out)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        sys.exit(f"ForgeRL: {exc}")


if __name__ == "__main__":
    main()
