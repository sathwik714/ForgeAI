# ForgeAI

**ForgeRL** trains a small policy to select code repairs, then checks its changes in a disposable workspace. A separate, optional Ollama agent can use the same tools to propose its own edits.

Start with the CPU demo. Python 3.11+ is the only requirement. The demo trains from zero weights, runs two policies under two budgets, and writes every evaluation action to disk.

## Quick start

```shell
git clone https://github.com/sathwik714/ForgeAI.git
cd ForgeAI
python -m unittest discover -v
python -m forgerl demo
python -m forgerl run --policy runs/demo/policy.json --task test-guard-7
python -m forgerl replay runs/run/trajectory.jsonl
```

In the last example, the original function divides by zero. The policy observes the failing input, selects a division guard and keeps the offset outside the guard. The verifier checks all three suites. The replay rebuilds the workspace, repeats the saved actions, and compares the resulting observations, rewards and source hashes.

```diff
 def solve(a, b):
-    return (a // b) + 7
+    return ((a // b if b else 0)) + 7
```

## Try a two-module repair

The [inventory fixture](examples/inventory) contains a protected stock-limit helper, a faulty order calculation, the issue and public tests. The grader lives outside the working tree. After running the demo, try

```shell
python -m forgerl run --fixture examples/inventory --policy runs/demo/policy.json --out runs/inventory
python -m forgerl replay runs/inventory/trajectory.jsonl --fixture examples/inventory
```

For eight items in stock and three reserved, the broken code adds the reservation and caps the answer at eight. The repair subtracts three to return five. The helper still clamps negative values to zero. Look at the [recorded trace](examples/inventory.jsonl) to see the original error and public test results.

## Reference experiment

Measured on the bundled tasks with seed 42, 25 epochs, and the local interpreter. The fixed baseline tries applicable edits in declaration order. The trained policy ranks the same edits. Both skip unchanged and duplicate proposals at evaluation time.

| Agent | Edit budget | Solved | Mean reward |
|---|---:|---:|---:|
| Fixed order | 1 | 8/18 | 0.465 |
| Learned | 1 | 14/18 | 0.780 |
| Fixed order | 3 | 10/18 | 0.599 |
| Learned | 3 | 14/18 | 0.775 |

The learned policy missed both sum and product variants at both budgets. More attempts changed partial credit on the failures. The test split holds out offsets and specific tasks. Bug families and prompt templates repeat across splits, so these results measure a narrow form of generalization. These are local results only. No official AlgoTune, CodeClash or SWE-bench score is claimed.

Inspect [the saved summary](examples/summary.json) and [a recorded episode](examples/guard.jsonl). Each demo run also saves a policy checkpoint, the validation sweep and per-task diffs. Use `--out runs/another-name` to preserve earlier runs.

## What learns

The model is a linear softmax policy over eight transformations grouped into four [skills](forgerl/skills). It learns from issue words and public error categories. The built-in edits are handwritten. The optional language model receives skill instructions, uses the environment tools and generates full replacement files. Its weights stay frozen.

1. **Inner loop.** For each reward configuration, a contextual bandit samples edits on 36 training tasks. REINFORCE updates the policy with a moving reward baseline. Deterministic one-edit outcomes are cached, and only the sampled outcome drives each update.
2. **Outer loop.** A grid search tries partial-credit multipliers of 0, 0.25, 0.5 and 1. It selects the policy with the highest expected one-move exact success on 18 validation tasks, before filtering no-op proposals. The validation criterion stays fixed.
3. **Evaluation.** Compare the selected policy against the baseline on 18 separate tasks. One edit and three edits are bounded search budgets, not independent pass@k samples.

```shell
python -m forgerl train --seed 42 --epochs 25
python -m forgerl evaluate --policy runs/train/policy.json
python -m forgerl list
python -m forgerl run --fixture examples/custom.json
python -m forgerl replay runs/run/trajectory.jsonl --fixture examples/custom.json
```

## Tool contract and reward

Each reset creates a fresh directory containing an issue, public cases and an editable source file. Allowed actions are `read`, `edit`, `test` and `submit`. Public tests give feedback. Submission ends the episode. A ten-action budget prevents open-ended retries.

| Component | Weight | Measurement |
|---|---:|---|
| Public cases | 0.50 | Fraction with exact integer outputs |
| Private cases | 0.25 | Fraction passed on submission |
| Regression cases | 0.15 | Fraction passed on fixed compatibility cases |
| Diff size | 0.05 | Full credit for up to two added or deleted lines, decaying thereafter |
| Tool use | 0.05 | Fraction of the action budget remaining at the start of submission |

Only fully correct submissions receive the last two bonuses. A protected-file edit, integrity failure, invalid program, unchanged submission or budget expiry earns zero. A passing public suite alone does not establish success. The independent grader retains expected values and uses the tracked candidate. File checks and private cases reduce opportunities to game the rubric. They cannot guarantee correctness beyond tested inputs.

## Execution boundary

The local backend interprets a small Python expression tree. It never executes model-supplied Python on the host. The grammar allows one `solve(a, b)` function returning integer arithmetic, comparisons and conditionals. The inventory fixture additionally permits a single import from its protected stock module and one call to its validated clamp function. General imports, arbitrary calls, loops, shell commands and access to other files are unavailable. The model cannot read private cases through the tools. A person with access to this source repository can inspect the fixtures.

For an isolated CPython check, start Docker with Linux containers, then run

```shell
docker pull python:3.13-alpine
python -m forgerl run --backend docker --task test-guard-7 --policy runs/demo/policy.json
```

The Docker backend validates the same grammar and sends only the reconstructed function and inputs to a fresh container. It disables networking, drops capabilities, caps CPU, memory, processes and runtime, and mounts no host directories. Docker failures stop evaluation. Training always uses the local interpreter. This project is a constrained research environment. Do not use it as a public service for arbitrary untrusted repositories.

## Optional local coding model

With Ollama running locally, pull the model once and try one episode.

```shell
ollama pull qwen2.5-coder:1.5b
python -m forgerl run --ollama qwen2.5-coder:1.5b --task test-guard-7 --out runs/llm
```

The client requests structured actions from `127.0.0.1:11434`. Malformed actions consume budget. The final step is reserved for submission. The task text, code and public feedback go to your configured local model. Use public or synthetic examples. Logs contain code and test observations.

## Where to read the code

| File | Role |
|---|---|
| [tasks.py](forgerl/tasks.py) | Task generation, split selection and fixture format |
| [environment.py](forgerl/environment.py) | Workspace lifecycle, tools, integrity checks and grading |
| [sandbox.py](forgerl/sandbox.py) | Expression validation, interpreter and Docker worker |
| [policy.py](forgerl/policy.py) | Repair moves, training and bilevel selection |
| [ollama.py](forgerl/ollama.py) | Optional LLM tool loop |
| [__main__.py](forgerl/__main__.py) | CLI, experiment artifacts and replay |

## Further reading

- [SWE-Gym](https://proceedings.mlr.press/v267/pan25g.html) covers training agents and verifiers on repository tasks.
- [Bilevel programming for hyperparameter optimization and meta-learning](https://proceedings.mlr.press/v80/franceschi18a.html) describes the general nested optimization framework.
- [Docker resource controls](https://docs.docker.com/engine/containers/resource_constraints/) and [Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs) document the optional backends.
