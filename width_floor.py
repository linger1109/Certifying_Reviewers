"""How much of the TPR range width comes from luck alone, and does it depend on the reviewer? (computed after the test was scored)"""
import json, numpy as np
from collections import defaultdict
from math import comb
def width(T, p):
    c = np.cumsum([comb(T, k) * p**k * (1 - p)**(T - k) for k in range(T + 1)]); q = lambda a: int(np.searchsorted(c, a - 1e-12)) / T
    return q(.95) - q(.05)
R = [r for r in json.load(open("outputs/main/test.json")) if r["tag"].startswith("1 ") and r["method"] == "certifier+flags"]
for nm in ("TPR", "TNR"):
    x = [r for r in R if r["rate"] == nm]; P = defaultdict(lambda: [0, 0])
    for r in x: P[r["extractor"], r["reviewer"]][0] += r["y"] * r["T"]; P[r["extractor"], r["reviewer"]][1] += r["T"]
    w = np.array([r["hi"] - r["lo"] for r in x]); T = np.array([r["T"] for r in x])
    known = np.array([width(r["T"], P[r["extractor"], r["reviewer"]][0] / P[r["extractor"], r["reviewer"]][1]) for r in x])
    shr = []
    for r in x: a, n = P[r["extractor"], r["reviewer"]]; shr.append(width(r["T"], (r["y"] * r["T"] + 5 * a / n) / (r["T"] + 5)))
    print(nm, "n", len(x), "median T", np.median(T), "width", w.mean().round(3), "| luck only, pipeline rate known", known.mean().round(3), "| luck only, review rate (shrunk)", np.mean(shr).round(3))
    for a, b in ((3, 5), (6, 10), (11, 20), (21, 60)):
        g = (T >= a) & (T <= b)
        if g.any(): print("  T", a, b, "n", g.sum(), "width", w[g].mean().round(2), "luck", known[g].mean().round(2), "by reviewer", {v[7:]: round(float(np.mean([w[i] for i in np.where(g)[0] if x[i]["reviewer"] == v])), 2) for v in sorted({r["reviewer"] for r in x})})
    for e in sorted({r["extractor"] for r in x}): print("  ", e, "mean T", np.mean([r["T"] for r in x if r["extractor"] == e]).round(1), {v[7:]: round(float(np.mean([r["hi"] - r["lo"] for r in x if r["extractor"] == e and r["reviewer"] == v])), 2) for v in sorted({r["reviewer"] for r in x})})
    ss = ((w - w.mean())**2).sum()
    for key, f in (("reviewer", lambda r: r["reviewer"]), ("number of answers", lambda r: r["T"]), ("extractor", lambda r: r["extractor"])):
        G = defaultdict(list)
        for r, v in zip(x, w): G[f(r)].append(v)
        print("   share of width variation explained by", key, round(sum(len(v) * (np.mean(v) - w.mean())**2 for v in G.values()) / ss, 2))
print("example, true TPR 0.8:", {T: round(width(T, .8), 2) for T in (6, 10, 20, 50, 100, 200)})
