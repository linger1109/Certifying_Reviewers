"""Tests 4 and 5, method differences with CIs, agreement baseline and checks. Usage: python checks.py <test.json or bank json> <set> [set ...]"""
import glob, json, sys; sys.path.insert(0, "code")
import numpy as np
from scipy.stats import spearmanr
from collections import Counter, defaultdict
from load import *
import independence as ind
RNG = np.random.default_rng(598)
def ci(f, by, n=2000):
    ks = list(by); b = [f([x for k in RNG.choice(len(ks), len(ks)) for x in by[ks[k]]]) for _ in range(n)]; return np.nanquantile(b, [.025, .975])
def diffs(path):
    R = json.load(open(path)); tags = list(dict.fromkeys(r["tag"] for r in R))
    for t in tags:
        for rate in ("TPR", "TNR"):
            g = defaultdict(dict)
            for r in R:
                if r["tag"] == t and r["rate"] == rate: g[(r["review"], r["extractor"], r["reviewer"])][r["method"]] = r
            by = defaultdict(list)
            for k, m in g.items():
                if {"pooled", "bootstrap", "certifier", "certifier+flags"} <= set(m): by[k[0]].append(m)
            al = [m for v in by.values() for m in v]
            if len(by) < 3: continue
            print(f"\n{t} {rate}: {len(by)} reviews, {len(al)} review-pipeline pairs")
            for m in ("pooled", "bootstrap", "certifier", "certifier+flags"):
                f = lambda L, q: np.mean([x[m][q] for x in L]); c = ci(lambda L: f(L, "covered"), by)
                s = f"   {m:16s} coverage {f(al,'covered'):.0%} [{c[0]:.0%}, {c[1]:.0%}] score {f(al,'score'):.2f} err {f(al,'err'):.3f} width {np.mean([x[m]['rate_hi']-x[m]['rate_lo'] for x in al]):.2f}"
                if m.startswith("cert"):
                    for q in ("covered", "score", "err"):
                        d = lambda L: np.mean([x[m][q] - x["pooled"][q] for x in L]); e = ci(d, by); s += f" | {q} vs pooled {d(al):+.2f} [{e[0]:+.2f}, {e[1]:+.2f}]"
                print(s)
def independence(sets):
    for nm, sj in (("all questions", False), ("factual only", True)):
        r = ind.gather(sets, sj); p = ind.stat(r); by = defaultdict(list); [by[x[0]].append(x) for x in r]; c = ci(lambda L: ind.stat(L)[4], by)
        print(f"{nm}: only Haiku picked n={p[5]}: Haiku {p[0]:.0%} Sonnet {p[1]:.0%} | only Sonnet picked n={p[6]}: Haiku {p[2]:.0%} Sonnet {p[3]:.0%} | penalty {p[4]:+.1%} [{c[0]:+.1%}, {c[1]:+.1%}]")
def rates(sets, e, r, keep=lambda i: True):
    t = np.zeros(4)
    for s in sets:
        for v in counts(s, e, r, keep).values(): t += v
    return t
def show(t): return f"TPR {t[2]/max(t[1],1):.2f} (of {int(t[1])}) TNR {t[3]/max(t[0]-t[1],1):.2f} (of {int(t[0]-t[1])}) agreement {(t[1]-t[2]+t[3])/max(t[0],1):.2f} left wrong after review {(t[1]-t[2])/max(t[1]-t[2]+t[3],1):.3f} before {t[1]/max(t[0],1):.3f}"
def main(path, sets):
    diffs(path); print("\n== independence"); independence(sets)
    print("\n== rates by pipeline"); A = []
    for e in EX:
        for r in ("review_haiku", "review_skim_haiku", "review_sonnet", "review_qwen3B", "review_opus", "approve_all"):
            t = rates(sets, e, r)
            if t[1] >= 10: print(f"{e[8:]:10s} {r:18s} {show(t)}"); A.append(((t[1]-t[2]+t[3])/t[0], t[2]/t[1], r))
    B = [a for a in A if a[2] != "approve_all"]; print("agreement vs TPR over pipelines: Spearman %.2f (n=%d), with approve-all %.2f" % (spearmanr([a[0] for a in B], [a[1] for a in B])[0], len(B), spearmanr([a[0] for a in A], [a[1] for a in A])[0]))
    print("\n== Test 5: certificate earned on the weak extractor, used on the reviewer's own model")
    for e, r in (("extract_haiku", "review_haiku"), ("extract_sonnet", "review_sonnet"), ("extract_qwen3B", "review_qwen3B")):
        a, b = rates(["health_bank"], "extract_abs_haiku", r), rates(sets, e, r)
        if b[1]: print(r, "bank TPR on weak extractor %.2f, here on own model %.2f" % (a[2]/a[1], b[2]/b[1]))
    print("\n== disputed answers removed")
    for e, r in (("extract_abs_haiku", "review_haiku"), ("extract_abs_haiku", "review_sonnet"), ("extract_haiku", "review_haiku"), ("extract_sonnet", "review_sonnet")):
        bad = set()
        for s in sets:
            h, q = answers(s, "extract_haiku"), answers(s, "extract_sonnet") or answers(s, "extract_qwen3B")
            bad |= {k for k in h if h[k] == q.get(k) and h[k] != items(s)[k]["gold"]}
        print(e[8:], r, "|", show(rates(sets, e, r)), "| without", len(bad), ":", show(rates(sets, e, r, lambda i: i["id"] not in bad)))
    print("\n== without the paper"); print("haiku", show(rates(sets, "extract_abs_haiku", "closed_haiku"))); print("sonnet", show(rates(sets, "extract_abs_haiku", "closed_sonnet")))
    print("\n== by question type (abstract-only Haiku extractor)")
    for ty in ("number", "category", "short text", "long text", "judgement"):
        for r in ("review_haiku", "review_sonnet"): print(ty, r, show(rates(sets, "extract_abs_haiku", r, lambda i: i["type"] == ty)))
def bank_vs_new(sets):
    """Can label-free features tell bank reviews from new ones? Logistic regression, leave one review out, AUROC."""
    from scipy.optimize import minimize
    def feats(s):
        I, V, E, d = items(s), verdicts(s, "review_haiku"), answers(s, "extract_abs_haiku"), defaultdict(list)
        for k, o in E.items():
            if (k, o) in V: d[I[k]["review"]].append((V[(k, o)], I[k]["type"] == "judgement", I[k]["type"] == "category", I[k]["type"] == "number", len(I[k]["options"][o]) / 200))
        return [np.mean(v, 0) for v in d.values()]
    for s in sets:
        a, b = feats("health_bank"), feats(s); X = np.array(a + b, float); y = np.r_[np.zeros(len(a)), np.ones(len(b))]; X = np.c_[(X - X.mean(0)) / X.std(0), np.ones(len(X))]; P = []
        for i in range(len(y)):
            m = np.arange(len(y)) != i; f = lambda w: np.logaddexp(0, -(2 * y[m] - 1) * (X[m] @ w)).sum() + .5 * (w[:-1] ** 2).sum(); P.append(X[i] @ minimize(f, np.zeros(X.shape[1])).x)
        P = np.array(P); print("health bank vs", s, "AUROC %.2f" % np.mean([(p > q) + .5 * (p == q) for p in P[y == 1] for q in P[y == 0]]))
def costs():
    c = defaultdict(lambda: [0, 0, 0, 0]); M = Counter()
    for f in glob.glob("outputs/main/*/*/*.json") + glob.glob("outputs/main/*/*/*/*.json"):
        if "packs" in f.replace("\\", "/"): continue
        j = json.load(open(f)); M.update(j["model"]); k = j["model"][0]; c[k][0] += 1; c[k][1] += j["tokens_in"]; c[k][2] += j["tokens_out"]; c[k][3] += j["cost"] or 0
    for k, v in c.items(): print(k, v[0], "calls", round(v[1] / 1e6, 2), "M tokens in", round(v[2] / 1e6, 3), "M out", "$%.2f" % v[3])
if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:]); print("\n== bank vs new"); bank_vs_new([s for s in ("health_test", "nonhealth_bank", "nonhealth_test") if s in sys.argv[2:]]); print("\n== cost"); costs()
