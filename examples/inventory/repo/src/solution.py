from stock import clamp


def solve(a, b):
    return clamp(a + b, a)
