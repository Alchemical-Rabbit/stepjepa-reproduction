"""ProntoQA-style deductive syllogisms (Saparov & He, 2023), regenerated from
the description in arXiv 2611.40377 Sec. 4.1 / Appendix B.

The authors' generator was not consulted.

IMPORTANT (see notes/EXPERIMENT_LOG.md): the first version of this generator
attached distractor rules to chain concepts and then queried a distractor
destination as a "False" item.  Those destinations are reachable from the stated
fact, so every False label was wrong (50.9% label error rate, verified by a
reachability solver).  The fix keeps an *isolated* rule whose source is not
reachable, and queries its destination for False items.  `verify_labels` is now
run on every split so this class of bug cannot silently recur.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

CONCEPTS = [
    "wumpus", "zumpus", "yumpus", "numpus", "grimpus", "jompus", "dumpus",
    "bompus", "tumpus", "vumpus", "rimpus", "simpus", "fimpus", "gompus",
    "humpus", "pumpus", "kumpus", "lumpus", "mumpus", "qumpus",
]
NAMES = ["Fae", "Alex", "Sam", "Polly", "Rex", "Luna", "Milo", "Nina", "Otis", "Zoe"]


@dataclass
class Problem:
    prompt: str
    steps: list[str]
    answer: str
    depth: int
    s0: str = "start ."


def reachable(rules, start):
    reach = {start}
    changed = True
    while changed:
        changed = False
        for a, b in rules:
            if a in reach and b not in reach:
                reach.add(b)
                changed = True
    return reach


def make_problem(rng: random.Random, depth: int, n_distract: int = 2) -> Problem:
    chain = rng.sample(CONCEPTS, depth + 1)
    rules = [(chain[i], chain[i + 1]) for i in range(depth)]
    pool = [c for c in CONCEPTS if c not in set(chain)]
    rng.shuffle(pool)
    # reachable-but-irrelevant branches off the chain
    distractors = []
    for _ in range(n_distract):
        if not pool:
            break
        distractors.append((chain[rng.randrange(depth + 1)], pool.pop()))
    # an isolated rule: its source is unreachable from the stated fact, so its
    # destination is unreachable too.  Present in BOTH polarities so rule count
    # and shape carry no label information.
    iso_src, iso_dst = pool.pop(), pool.pop()
    isolated = (iso_src, iso_dst)
    name = rng.choice(NAMES)
    positive = rng.random() < 0.5
    target = chain[-1] if positive else iso_dst
    answer = "True" if positive else "False"
    steps = [f"{name} is a {chain[i]}." for i in range(1, depth + 1)]
    all_rules = rules + distractors + [isolated]
    rng.shuffle(all_rules)
    rule_text = " ".join(f"Every {a} is a {b}." for a, b in all_rules)
    prompt = f"{rule_text} {name} is a {chain[0]}. Q: {name} is a {target}. A:"
    return Problem(prompt, steps, answer, depth)


def parse(prompt):
    rules = re.findall(r"Every (\w+) is a (\w+)\.", prompt)
    m = re.search(r"(\w+) is a (\w+)\. Q: (\w+) is a (\w+)\.", prompt)
    if not m:
        raise ValueError(f"unparseable prompt: {prompt}")
    name, start, qname, target = m.groups()
    return rules, start, target


def verify_labels(problems) -> None:
    """Assert every gold answer equals symbolic reachability.  Raises on error."""
    bad = []
    for i, p in enumerate(problems):
        rules, start, target = parse(p.prompt)
        truth = target in reachable(rules, start)
        if truth != (p.answer == "True"):
            bad.append(i)
    if bad:
        raise AssertionError(
            f"{len(bad)}/{len(problems)} ProntoQA labels disagree with the "
            f"reachability solver (first indices {bad[:5]})")


def generate_split(seed: int, n: int, depth: int, n_distract: int = 2,
                   s0_mode: str = "neutral") -> list[Problem]:
    rng = random.Random(seed)
    seen = set()
    out = []
    while len(out) < n:
        p = make_problem(rng, depth, n_distract)
        if p.prompt in seen:
            continue
        seen.add(p.prompt)
        if s0_mode == "query":
            p.s0 = p.prompt.split("Q: ")[-1]
        out.append(p)
    verify_labels(out)
    return out


def generate_dataset(seed: int, n_train: int, n_val: int, n_test: int, depth: int,
                     n_distract: int = 2, s0_mode: str = "neutral"):
    return {
        "train": generate_split(seed, n_train, depth, n_distract, s0_mode),
        "val": generate_split(seed + 1, n_val, depth, n_distract, s0_mode),
        "test": generate_split(seed + 2, n_test, depth, n_distract, s0_mode),
    }
