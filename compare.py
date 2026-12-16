import os; os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, json, time; sys.path.insert(0, "code")
import numpy as np
import certifier2 as c2
from evaluate import interval, crps_like_width, table
from load import *
REV = ("review_haiku", "review_skim_haiku", "review_sonnet", "review_qwen3B")
def grouped(sets, e, r, fields=None):
    out = {}
    for s in sets:
        a, b = counts(s, e, r, lambda i: i["type"] != "judgement"), counts(s, e, r, lambda i: i["type"] == "judgement")
        for k in set(a) | set(b):
            if fields is None or field_of()[k] in fields: out[k] = [a.get(k, [0] * 4), b.get(k, [0] * 4)]
    return out
def run(train, test, loo, tag, seed=0, min_T=3, nb=4000):
    rng = np.random.default_rng(seed); keys = list(train); D = np.array([train[k] for k in keys], float); post, rh = c2.fit(D, seed=seed); W = c2.loo_weights(post, D) if loo else None; rec = []
    for k, c in test.items():
        c = np.array(c, int); n, w, tp, tn = c.sum(0); r = n - w; ng = c[:, 0]; fl = c[:, 2] + (c[:, 0] - c[:, 1] - c[:, 3])
        T = np.array([train[j] for j in keys if not (loo and j == k)], float).sum(1); t = T.sum(0); b = T[rng.integers(0, len(T), (nb, len(T)))].sum(1)
        wt = W[:, keys.index(k)] if loo else None
        M = {"pooled": (np.c_[rng.beta(t[2] + .5, t[1] - t[2] + .5, nb), rng.beta(t[3] + .5, t[0] - t[1] - t[3] + .5, nb)], None), "bootstrap": (np.c_[b[:, 2] / np.maximum(b[:, 1], 1), b[:, 3] / np.maximum(b[:, 0] - b[:, 1], 1)], None)}
        S3 = {"certifier": c2.simulate(post, ng, rng, wt), "certifier+flags": c2.simulate(post, ng, rng, wt, fl)}; N = int(n)
        for m, (x, q) in S3.items():                      # right/wrong totals are not assumed known here
            for j, (nm, TT, y, den, num) in enumerate((("TPR", w, tp, q[:, 0], q[:, 1]), ("TNR", r, tn, N - q[:, 0], q[:, 2]))):
                if TT < min_T: continue
                g = den >= min_T
                if g.sum() < 50: continue
                obs = num[g] / den[g]; lo, hi = interval(obs); a, z = interval(x[:, j + 1])
                rec.append(dict(tag=tag, review=k, method=m, rate=nm, y=float(y / TT), T=int(TT), lo=float(lo), hi=float(hi), rate_lo=float(a), rate_hi=float(z), covered=bool(lo - 1e-9 <= y / TT <= hi + 1e-9), score=float(crps_like_width(lo, hi, y / TT)), err=float(abs(x[:, j + 1].mean() - y / TT))))
        for m, (x, u) in M.items():
            for j, (nm, TT, y) in enumerate((("TPR", w, tp), ("TNR", r, tn))):
                if TT < min_T: continue
                obs = rng.binomial(TT, np.clip(x[:, j], 0, 1)) / TT; lo, hi = interval(obs, u); a, z = interval(x[:, j], u)
                rec.append(dict(tag=tag, review=k, method=m, rate=nm, y=float(y / TT), T=int(TT), lo=float(lo), hi=float(hi), rate_lo=float(a), rate_hi=float(z), covered=bool(lo - 1e-9 <= y / TT <= hi + 1e-9), score=float(crps_like_width(lo, hi, y / TT)), err=float(abs(np.average(x[:, j], weights=u) - y / TT))))
    return rec, rh
def job(a):
    tag, trs, trf, tes, tef, e, r, loo = a; tr, te = grouped(trs, e, r, trf), grouped(tes, e, r, tef)
    if len(tr) < 4 or not te: return []
    t = time.time(); rec, rh = run(tr, tr if loo else te, loo, tag)
    for x in rec: x.update(extractor=e, reviewer=r)
    print(tag, e[8:], r[7:], len(tr), "->", len(te), "rhat", round(rh, 2), round(time.time() - t), "s", flush=True); return rec
def go(jobs, out):
    from multiprocessing import Pool
    from collections import defaultdict
    with Pool(9) as P: R = sum(P.map(job, jobs, chunksize=1), [])
    json.dump(R, open(out, "w")); g = defaultdict(list)
    for x in R: g[x["tag"]].append(x)
    for k, v in g.items(): print("\n##", k); table(v)
if __name__ == "__main__":
    H, N, h = ["health_bank"], ["nonhealth_bank"], ("review_haiku", "review_skim_haiku", "review_sonnet")
    J = [("health LOO", H, None, H, None, e, r, True) for e in EX for r in h]
    J += [("health -> nonhealth", H, None, N, None, e, r, False) for e in ("extract_abs_haiku", "extract_haiku", "extract_qwen3B") for r in h[:2]] + [("health -> nonhealth", H, None, N, None, "extract_abs_haiku", h[2], False)]
    go(J, "outputs/main/bank_v3.json")
