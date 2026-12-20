"""iGSM-Small: compact arithmetic variable-dependency DAGs with decoy definitions.

Regenerated from arXiv 2611.40377 Appendix B ("iGSM-Small Arithmetic DAGs") and
Sec. 4.4 / Table 10 (hop-by-hop conditional arithmetic).  The authors' generator
was not consulted.

Layout: a chain of `n_ops` operations (each consumes the previous result plus a
fresh leaf or an earlier result, so exactly `n_ops` ops are ancestors of the
query), plus decoy definitions that are never needed.  Definitions are shuffled
in the prompt.  s_0 is the prompt-stated query, per Appendix B.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .prontoqa import Problem

OPS = ["+", "-", "*"]


@dataclass
class IGSMProblem(Problem):
    values: dict = None
    needed: list = None


def make_problem(rng: random.Random, n_ops: int, n_decoy: int = 3,
                 max_val: int = 300) -> Problem:
    defs = []          # (var, text, value)
    values = {}
    leaves = []
    for i in range(n_ops + 1):
        v = f"v{i}"
        val = rng.randint(1, 9)
        values[v] = val
        leaves.append(v)
        defs.append((v, f"{v} = {val} .", val))
    chain = ["v0"]
    needed = []
    for i in range(1, n_ops + 1):
        var = f"x{i}"
        a = chain[-1]
        b = rng.choice(leaves)
        op = rng.choice(OPS)
        av, bv = values[a], values[b]
        if op == "+":
            val = av + bv
        elif op == "-":
            val = av - bv
            if val < 0:
                op, val = "+", av + bv
        else:
            val = av * bv
            if val > max_val:
                op, val = "+", av + bv
        if val > max_val:
            op, val = "-", abs(av - bv)
            if av < bv:
                a, b = b, a
                av, bv = bv, av
            val = av - bv
        text = f"{var} = {a} {op} {b} = {val} ."
        values[var] = val
        defs.append((var, text, val))
        needed.append(text)
        chain.append(var)
    target = chain[-1]
    for j in range(n_decoy):
        var = f"d{j}"
        a, b = rng.sample(leaves + chain[:-1], 2)
        op = rng.choice(["+", "*"])
        val = values[a] + values[b] if op == "+" else values[a] * values[b]
        if val > max_val:
            op, val = "+", values[a] + values[b]
        defs.append((var, f"{var} = {a} {op} {b} = {val} .", val))
    rng.shuffle(defs)
    prompt = " ".join(d[1] for d in defs) + f" question : what is {target} ?"
    steps = [s.rstrip(" .") for s in needed]
    answer = str(values[target])
    p = Problem(prompt, steps, answer, n_ops)
    p.s0 = f"question : what is {target} ?"
    return p


def verify_arithmetic(problems) -> None:
    """Assert every definition, step and final answer is arithmetically correct.

    Definitions are shuffled in the prompt, so values are resolved as a fixed
    point rather than in prompt order.
    """
    import re

    def apply(a, op, b):
        return a + b if op == "+" else (a - b if op == "-" else a * b)

    for i, p in enumerate(problems):
        defs = re.findall(r"(\w+) = ([^.]*) \.", p.prompt)
        vals, pending = {}, list(defs)
        while pending:
            rest, progressed = [], False
            for var, expr in pending:
                expr = expr.strip()
                m = re.fullmatch(r"(-?\d+)", expr)
                if m:
                    vals[var] = int(m.group(1)); progressed = True; continue
                m = re.fullmatch(r"(\w+) ([+*\-]) (\w+) = (-?\d+)", expr)
                if m and m.group(1) in vals and m.group(3) in vals:
                    a, op, b, v = m.groups()
                    if apply(vals[a], op, vals[b]) != int(v):
                        raise AssertionError(f"problem {i}: bad definition {expr}")
                    vals[var] = int(v); progressed = True; continue
                rest.append((var, expr))
            pending = rest
            if not progressed:
                raise AssertionError(f"problem {i}: unresolved definitions {pending}")
        tgt = re.search(r"what is (\w+) \?", p.prompt).group(1)
        if str(vals[tgt]) != p.answer:
            raise AssertionError(f"problem {i}: answer {p.answer} != {vals[tgt]}")
        for s in p.steps:
            m = re.fullmatch(r"(\w+) = (\w+) ([+*\-]) (\w+) = (-?\d+)", s)
            if not m:
                raise AssertionError(f"problem {i}: unparseable step {s}")
            var, a, op, b, v = m.groups()
            if apply(vals[a], op, vals[b]) != int(v) or vals.get(var) != int(v):
                raise AssertionError(f"problem {i}: bad step {s}")


def generate_split(seed: int, n: int, depths, n_decoy: int = 3):
    rng = random.Random(seed)
    seen = set()
    out = []
    while len(out) < n:
        d = rng.choice(depths)
        p = make_problem(rng, d, n_decoy)
        if p.prompt in seen:
            continue
        seen.add(p.prompt)
        out.append(p)
    verify_arithmetic(out)
    return out


def generate_dataset(seed: int, n_train: int, n_val: int, n_test: int,
                     train_depths=(3, 4, 5, 6), n_decoy: int = 3):
    return {
        "train": generate_split(seed, n_train, list(train_depths), n_decoy),
        "val": generate_split(seed + 1, n_val, list(train_depths), n_decoy),
        "test": generate_split(seed + 2, n_test, list(train_depths), n_decoy),
        "test8": generate_split(seed + 3, n_test, [8], n_decoy),
        "test10": generate_split(seed + 4, n_test, [10], n_decoy),
    }
