"""Compare the certifier with simpler ways of predicting a new review's rates. bank mode = leave one review out."""
import json, sys; sys.path.insert(0, "code")
import numpy as np
from scipy.stats import norm
from certifier import *
from load import *

def draw_counts(th, trials, rng): return rng.binomial(trials, expit(th)) / trials

def crps_like_width(lo, hi, y, a=.1): return (hi - lo) + 2 / a * max(lo - y, 0) + 2 / a * max(y - hi, 0)     # interval score, lower is better

def methods(train, test, post, weights, rng, n_boot=4000):
    """Predicted draws of the observed (TPR, TNR) of one unseen review, per method."""
    D = np.array(train, float); n, w, tp, tn = test; r = n - w; t = D.sum(0); out = {}
    P = {"pooled": (rng.beta(t[2] + .5, t[1] - t[2] + .5, n_boot), rng.beta(t[3] + .5, t[0] - t[1] - t[3] + .5, n_boot))}
    b = D[rng.integers(0, len(D), (n_boot, len(D)))].sum(1)
    P["bootstrap"] = (b[:, 2] / np.maximum(b[:, 1], 1), b[:, 3] / np.maximum(b[:, 0] - b[:, 1], 1))         # T10 idea: CI for the average, resampling clusters
    th = new_review(post, rng, weights, n_boot * 2); P["certifier"] = (expit(th[:, 1]), expit(th[:, 2]))
    flagged = tp + r - tn; wt = flag_update(th, n, flagged)
    for k, (a, c) in P.items(): out[k] = (a, c, None)
    out["certifier+flags"] = (P["certifier"][0], P["certifier"][1], wt)
    return out

def evaluate(train_all, test_all, loo, seed=0, min_wrong=3):
    """*_all: {review: counts}. Returns per-review records. With loo the two are the same dict."""
    rng = np.random.default_rng(seed); keys = list(train_all); D = np.array([train_all[k] for k in keys], float)
    post, rh = fit(D, seed=seed); W = loo_weights(post, D) if loo else None; rec = []
    for k, c in test_all.items():
        n, w, tp, tn = map(int, c); r = n - w
        tr = [train_all[j] for j in keys if not (loo and j == k)]
        for m, (a, b, wt) in methods(tr, (n, w, tp, tn), post, W[:, keys.index(k)] if loo else None, rng).items():
            for nm, x, T, y in (("TPR", a, w, tp), ("TNR", b, r, tn)):
                if T < min_wrong: continue
                obs = rng.binomial(T, np.clip(x, 0, 1)) / T; lo, hi = interval(obs, wt); rl, rh_ = interval(x, wt)
                rec.append(dict(review=k, method=m, rate=nm, y=y / T, T=T, lo=float(lo), hi=float(hi), rate_lo=float(rl), rate_hi=float(rh_),
                                covered=bool(lo - 1e-9 <= y / T <= hi + 1e-9), score=float(crps_like_width(lo, hi, y / T)), err=float(abs(np.average(x, weights=wt) - y / T))))
    return rec, rh, post

def table(recs):
    from collections import defaultdict
    g = defaultdict(list)
    for r in recs: g[(r["method"], r["rate"])].append(r)
    for k, v in sorted(g.items()):
        print(f"{k[0]:16s} {k[1]} n={len(v):4d} coverage {np.mean([x['covered'] for x in v]):.0%}  width of rate range {np.mean([x['rate_hi'] - x['rate_lo'] for x in v]):.2f}  interval score {np.mean([x['score'] for x in v]):.2f}  abs error {np.mean([x['err'] for x in v]):.3f}")
