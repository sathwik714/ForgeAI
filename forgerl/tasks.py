"""Original integer-function repair tasks. Expected outputs stay with the grader."""
from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class Task:
    id: str
    split: str
    issue: str
    source: str
    public: tuple
    private: tuple
    regression: tuple
    stock: str = ""

    def __post_init__(self):
        if self.split not in ("train", "validation", "test"):
            raise ValueError("Invalid split")
        if not self.issue or not isinstance(self.source, str):
            raise ValueError("Missing issue or source")
        seen = set()
        for suite in (self.public, self.private, self.regression):
            if not 1 <= len(suite) <= 50:
                raise ValueError("Each suite requires 1 to 50 cases")
            for a, b, y in suite:
                if any(type(n) is not int or abs(n) > 10**9 for n in (a, b, y)):
                    raise ValueError("Expected small integer cases")
                if (a, b) in seen:
                    raise ValueError("Duplicate input across cases")
                seen.add((a, b))

    @classmethod
    def load(cls, path):
        path = Path(path)
        if path.is_dir():
            repo = path / "repo"
            def read(name):
                return (repo / name).read_text(encoding="utf8")
            return cls(**json.loads((path/"grader.json").read_text(encoding="utf8")),
                       issue=read("ISSUE.md"), source=read("src/solution.py"),
                       stock=read("src/stock.py"), public=json.loads(read("tests/public.json")))
        return cls(**json.loads(path.read_text(encoding="utf8")))


def suite(split):
    """Vary offsets and inputs across splits. Families intentionally recur."""
    offsets = {"train": (1, 2, 3, 4), "validation": (5, 6), "test": (7, 8)}[split]
    for k in offsets:
        recipes = [
            ("sum", "Add a and b", "a - b", lambda a,b: a+b),
            ("difference", "Subtract b from a", "a + b", lambda a,b: a-b),
            ("product", "Multiply a by b", "a + b", lambda a,b: a*b),
            ("floor", "Use floor division of a by nonzero b", "a % b", lambda a,b: a//b),
            ("remainder", "Return the remainder of a modulo nonzero b", "a // b", lambda a,b: a%b),
            ("boundary", "Return one if a is at least b and zero otherwise",
             "1 if a > b else 0", lambda a,b: int(a>=b)),
            ("ceiling", "Return one if a is at most b and zero otherwise",
             "1 if a < b else 0", lambda a,b: int(a<=b)),
            ("guard", "Use floor division but return zero before the offset if b is zero",
             "a // b", lambda a,b: a//b if b else 0),
            ("syntax", "Repair the declaration and preserve the sum of a and b",
             "a + b", lambda a,b: a+b),
        ]
        for name, instruction, expr, fn in recipes:
            source = "def solve(a, b)" + ("" if name == "syntax" else ":")
            source += f"\n    return ({expr}) + {k}\n"
            def cases(inputs):
                return tuple((a,b,fn(a,b)+k) for a,b in inputs)

            extra = [(k, 0)] if name == "guard" else []
            hidden = [(-k, 0)] if name == "guard" else []
            yield Task(f"{split}-{name}-{k}", split,
                       f"{instruction}. Then add a fixed offset of {k}. Return an integer.",
                       source, cases(extra + [(k,k), (k+5,2), (-3,k+1)]),
                       cases(hidden + [(-k,-k), (0,-2), (k+9,-3), (1,k+9)]),
                       cases([(0,1), (12,4), (-5,3)]))
