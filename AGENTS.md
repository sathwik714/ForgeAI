# Working on ForgeAI

This repository contains ForgeRL, a Python 3.11+ research environment. Keep the CPU demo runnable from a checkout with the standard library alone.

## Development checks

- Run `python -m unittest discover -v` and `python -m forgerl demo` from the repository root.
- Replay `python -m forgerl replay examples/inventory.jsonl --fixture examples/inventory` when changing the tool contract. Document schema changes before replacing recorded examples.
- For Docker checks, pull `python:3.13-alpine`, set `FORGERL_DOCKER_TEST=1` and run the same tests. Keep container failures separate from agent mistakes.

## Experiment integrity

- Keep case outputs and private inputs out of agent messages. Compare predictions on the controller.
- Public test feedback can guide retries. Submission ends an episode. Reserve the test split for reporting.
- Keep generated files in `runs/`. Publish small examples deliberately, with seed, split, budget and model details.
- Check the interpreter and Docker implementations together when changing the grammar. Never add a fallback that executes candidate code directly on the host.
- Keep general model access behind typed actions. Preserve the source allowlist, resource limits and network restrictions.
- Distinguish measured local results, mocked integrations and externally verified results in documentation.
