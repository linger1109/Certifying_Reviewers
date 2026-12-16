"""Share of bad reviewers refused and good ones certified, from the saved decision test (computed after the test was scored)."""
import json, numpy as np
R = json.load(open("outputs/main/decision.json")); rng = np.random.default_rng(0)
RULES = (("agreement", .5), ("pooled", .5), ("certifier", .8), ("certifier+flags", .8))
def counts(x, m, c):
    ks = sorted({q["review"] for q in x}); ix = {k: i for i, k in enumerate(ks)}; A = np.zeros((len(ks), 4))
    for q in x: f = float(q[m]) >= c; i = ix[q["review"]]; A[i, 0 if q["ok"] else 2] += f; A[i, 1 if q["ok"] else 3] += 1
    return A
def rates(s): return 1 - s[..., 2] / s[..., 3], s[..., 0] / s[..., 1]
if __name__ == "__main__":
    for nm in ("TPR", "TNR"):
        X = [q for q in R if q["rate"] == nm]
        for th in (None, .5, .6, .7, .8, .9):
            x = [q for q in X if th is None or q["th"] == th]
            for m, c in RULES:
                A = counts(x, m, c); s = A.sum(0); b, g = rates(s); w = s[2] / max(s[0] + s[2], 1); t = ""
                if th is None:
                    W = rng.multinomial(len(A), [1 / len(A)] * len(A), 40000); B, G = rates(W @ A); P = rates(W @ counts(x, "pooled", .5))[0]
                    t = f"  refused CI {np.percentile(B, [2.5, 97.5]).round(3)} certified CI {np.percentile(G, [2.5, 97.5]).round(3)} refused minus pooled CI {np.percentile(B - P, [2.5, 97.5]).round(3)}"
                print(nm, th or "all", f"{m:16s} bad refused {b:.1%} good certified {g:.1%} wrong {w:.1%}{t}")
