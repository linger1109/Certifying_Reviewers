"""Matched independence test. Every reviewer grades the SAME wrong answers, so the difficulty of the answer cancels out:
compare the reviewer with another model on wrong answers its own model picked, and on wrong answers it did not pick."""
import sys, json; sys.path.insert(0, "code")
import numpy as np
from load import *
def gather(sets, skip_judgement=False):
    rows = []
    for s in sets:
        I = items(s); P = {e: answers(s, e) for e in EX}; V = {r: verdicts(s, r) for r in ("review_haiku", "review_sonnet")}
        for (k, o) in set(V["review_haiku"]) & set(V["review_sonnet"]):
            if o == I[k]["gold"] or (skip_judgement and I[k]["type"] == "judgement"): continue
            rows.append((I[k]["review"], P["extract_haiku"].get(k) == o, P["extract_sonnet"].get(k) == o, V["review_haiku"][(k, o)], V["review_sonnet"][(k, o)]))
    return rows
def stat(r):
    h = [x for x in r if x[1] and not x[2]]; s = [x for x in r if x[2] and not x[1]]; f = lambda x, j: np.mean([y[j] for y in x]) if x else np.nan
    a = [f(h, 3), f(h, 4), f(s, 3), f(s, 4)]; return a + [((a[1] - a[0]) + (a[2] - a[3])) / 2, len(h), len(s)]
if __name__ == "__main__":
    for nm, sj in (("all", False), ("no judgement", True)):
        r = gather(["health_bank"], sj); p = stat(r); by = {}
        for x in r: by.setdefault(x[0], []).append(x)
        rng = np.random.default_rng(0); ks = list(by); B = np.array([stat([x for k in rng.choice(ks, len(ks)) for x in by[k]]) for _ in range(2000)])
        print(nm, f"picked only by Haiku ({p[5]}): Haiku catches {p[0]:.0%}, Sonnet {p[1]:.0%} | picked only by Sonnet ({p[6]}): Haiku {p[2]:.0%}, Sonnet {p[3]:.0%} | own-error penalty {p[4]:.0%} 95% CI", np.nanquantile(B[:, 4], [.025, .975]).round(2))
