"""Finite integer language with two execution backends. Never eval on the host."""
import ast
import json
import operator
import shutil
import subprocess
import uuid


class Rejected(ValueError):
    pass


class InfrastructureError(RuntimeError):
    pass


OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.USub: operator.neg,
       ast.Gt: operator.gt, ast.GtE: operator.ge, ast.Lt: operator.lt, ast.LtE: operator.le,
       ast.Eq: operator.eq, ast.NotEq: operator.ne}
ALLOWED = (ast.Name, ast.Load, ast.BinOp, ast.UnaryOp, ast.IfExp, ast.Compare, ast.Constant, *OPS)


def parse(source):
    if not isinstance(source, str) or len(source) > 1500 or not source.isascii():
        raise Rejected("Use at most 1500 ASCII characters")
    try:
        module = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise Rejected(f"SyntaxError: {exc}") from None
    if len(module.body) != 1 or not isinstance(module.body[0], ast.FunctionDef):
        raise Rejected("One function required")
    f = module.body[0]
    args = f.args
    if (f.name != "solve" or f.decorator_list or f.returns or getattr(f, "type_params", [])
            or args.posonlyargs or args.kwonlyargs or args.defaults or args.vararg or args.kwarg
            or [a.arg for a in args.args] != ["a", "b"] or any(a.annotation for a in args.args)
            or len(f.body) != 1 or not isinstance(f.body[0], ast.Return) or f.body[0].value is None):
        raise Rejected("Expected def solve(a, b) with a single return expression")
    expr = f.body[0].value
    nodes = list(ast.walk(expr))
    if len(nodes) > 64:
        raise Rejected("Expression exceeds 64 nodes")
    for n in nodes:
        if type(n) not in ALLOWED:
            raise Rejected(f"Unsupported expression: {type(n).__name__}")
        if isinstance(n, ast.Name) and n.id not in ("a", "b"):
            raise Rejected("Only a and b are in scope")
        if isinstance(n, ast.Constant) and (type(n.value) is not int or abs(n.value) > 100000):
            raise Rejected("Only small integer constants")
        if isinstance(n, ast.Compare) and len(n.ops) != 1:
            raise Rejected("Use one comparison at a time")
    return expr


def interpret(node, values):
    def visit(n):
        return interpret(n, values)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return values[node.id]
    if isinstance(node, ast.IfExp):
        return visit(node.body if visit(node.test) else node.orelse)
    if isinstance(node, ast.Compare):
        return OPS[type(node.ops[0])](visit(node.left), visit(node.comparators[0]))
    if isinstance(node, ast.BinOp):
        return OPS[type(node.op)](visit(node.left), visit(node.right))
    if isinstance(node, ast.UnaryOp):
        return OPS[type(node.op)](visit(node.operand))
    raise Rejected("Invalid syntax tree")


def local(expr, inputs):
    results = []
    for a,b in inputs:
        try:
            results.append(interpret(expr, {"a": a, "b": b}))
        except ZeroDivisionError:
            results.append("ZeroDivisionError")
    return results


IMAGE = "python:3.13-alpine"
# Only the validated expression is reconstructed in the isolated CPython worker.
WORKER = """import sys, json
source, inputs = json.load(sys.stdin)
ns = {"__builtins__": {}}
exec(source, ns)
out = []
for a,b in inputs:
    try:
        out.append(ns["solve"](a,b))
    except ZeroDivisionError:
        out.append("ZeroDivisionError")
print(json.dumps(out))
"""


def docker(expr, inputs):
    if not shutil.which("docker"):
        raise InfrastructureError("Docker unavailable. Install Docker or use --backend local.")
    name = "forgerl-" + uuid.uuid4().hex
    code = "def solve(a, b):\n    return " + ast.unparse(expr)
    cmd = ["docker", "run", "--rm", "-i", "--name", name, "--pull=never",
           "--network=none", "--cap-drop=ALL", "--read-only", "--user=65534:65534",
           "--security-opt=no-new-privileges", "--memory=128m", "--cpus=0.5",
           "--pids-limit=16", IMAGE, "python", "-I", "-B", "-S", "-c", WORKER]
    try:
        result = subprocess.run(cmd, input=json.dumps([code, inputs]), text=True,
                                capture_output=True, timeout=15)
    except subprocess.TimeoutExpired:
        try:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            pass
        raise InfrastructureError("Container timed out") from None
    if result.returncode:
        raise InfrastructureError(f"Docker failed. Check daemon and docker pull {IMAGE}. "
                                  + result.stderr[:300])
    try:
        values = json.loads(result.stdout)
        if type(values) is list and len(values) == len(inputs):
            return values
    except ValueError:
        pass
    raise InfrastructureError("Invalid worker response")


def execute(source, inputs, backend="local"):
    tree = parse(source)
    return {"local": local, "docker": docker}[backend](tree, inputs)
