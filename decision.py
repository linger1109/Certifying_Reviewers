"""Certify-or-not decisions scored on new reviews, over a grid of thresholds."""
from compare import *
def one(a):
    trs, te_s, e, r = a; tr, te = grouped(trs, e, r), grouped(te_s, e, r); rng = np.random.default_rng(7); post, _ = c2.fit(np.array(list(tr.values()), float)); t = np.array(list(tr.values()), float).sum((0, 1)); out = []
    for k, c in te.items():
        c = np.array(c, int); n, w, tp, tn = c.sum(0); fl = c[:, 2] + c[:, 0] - c[:, 1] - c[:, 3]; agr = 1 - fl.sum() / n
        S = {"certifier": c2.simulate(post, c[:, 0], rng)[0], "certifier+flags": c2.simulate(post, c[:, 0], rng, flags=fl)[0]}
        for j, nm, T, y, pool in ((1, "TPR", w, tp, t[2] / t[1]), (2, "TNR", n - w, tn, t[3] / (t[0] - t[1]))):
            if T < 5: continue
            for th in (.5, .6, .7, .8, .9): out.append(dict(review=k, e=e, r=r, rate=nm, th=th, ok=bool(y / T >= th), pooled=bool(pool >= th), agreement=bool(agr >= th), **{m: float((x[:, j] >= th).mean()) for m, x in S.items()}))
    return out
if __name__ == "__main__":
    from multiprocessing import Pool
    h = ("review_haiku", "review_skim_haiku", "review_sonnet"); J = [(["health_bank"], ["health_test"], e, r) for e in EX for r in h] + [(["health_bank", "nonhealth_bank"], ["nonhealth_test"], e, r) for e in EX if e != "extract_sonnet" for r in h[:2]] + [(["health_bank", "nonhealth_bank"], ["nonhealth_test"], "extract_abs_haiku", h[2])]
    with Pool(9) as P: R = sum(P.map(one, J, chunksize=1), [])
    json.dump(R, open("outputs/main/decision.json", "w"))
    for nm in ("TPR", "TNR"):
        x = [q for q in R if q["rate"] == nm]
        for m, f in (("agreement", lambda q: q["agreement"]), ("pooled", lambda q: q["pooled"]), ("certifier", lambda q: q["certifier"] >= .8), ("certifier+flags", lambda q: q["certifier+flags"] >= .8)):
            c = [q for q in x if f(q)]; g = [q for q in x if q["ok"]]
            print(nm, f"{m:16s} certified {len(c):5d} of {len(x)}, wrongly {np.mean([not q['ok'] for q in c]) if c else 0:.0%}, good ones certified {np.mean([bool(f(q)) for q in g]):.0%}")
