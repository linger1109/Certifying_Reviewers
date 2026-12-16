"""Version 2 of the certifier: judgement questions and factual questions get their own average rates but share the review effect,
so a certificate can follow the question mix of the new review. Data D: (reviews, 2 groups, 4 counts). 12 parameters."""
import numpy as np
from scipy.special import expit, logsumexp
import certifier as c1
from certifier import Z, S, unpack, interval

def ll(p, D):
    mu, L = unpack(p[:, :9]); b = p[:, 9:12]; base = mu[:, None, :] + Z @ np.swapaxes(L, 1, 2); a = 0
    for g in (0, 1):
        n, w, tp, tn = D[:, g].T
        if n.sum() == 0: continue
        th = base + g * b[:, None, :]; r = n - w
        a = a + np.concatenate([-np.logaddexp(0, -th), -np.logaddexp(0, th)], -1) @ np.stack([w, tp, tn, n - w, w - tp, r - tn])
    return logsumexp(a, axis=1) - np.log(S)

def logprior(p): return c1.logprior(p[:, :9]) - .5 * ((p[:, 9:12] / 1.5) ** 2).sum(1)

def fit(D, chains=24, warm=2500, keep=400, thin=8, seed=0):
    D = np.asarray(D, float); rng = np.random.default_rng(seed); t = D[:, 0].sum(0)
    m = np.array([(t[1] + 1) / (t[0] + 2), (t[2] + 1) / (t[1] + 2), (t[3] + 1) / (t[0] - t[1] + 2)])
    p = np.r_[np.log(m / (1 - m)), np.log([.5] * 3), np.zeros(6)] + rng.normal(0, .1, (chains, 12))
    f = lambda q: ll(q, D).sum(1) + logprior(q); lp = f(p); sc, cov, hist, out = .4, np.diag([.04] * 3 + [.06] * 3 + [.1] * 3 + [.05] * 3), [], []
    for i in range(warm + keep * thin):
        if i and i % 100 == 0 and i <= warm: cov = np.cov(np.concatenate(hist[-300:]).T) + 1e-5 * np.eye(12)
        q = p + sc * rng.multivariate_normal(np.zeros(12), cov, chains); lq = f(q); ok = np.log(rng.random(chains)) < lq - lp
        p = np.where(ok[:, None], q, p); lp = np.where(ok, lq, lp); hist.append(p)
        if i < warm: sc *= np.exp((ok.mean() - .25) / np.sqrt(i / 20 + 1))
        elif (i - warm) % thin == 0: out.append(p)
    x = np.array(out); return x.reshape(-1, 12), float(np.sqrt(1 + x.mean(0).var(0, ddof=1) / x.var(0, ddof=1).mean(0)).max())

def loo_weights(post, D):
    lw = -np.concatenate([ll(c, np.asarray(D, float)) for c in np.array_split(post, 40)]); lw = np.minimum(lw, np.sort(lw, axis=0)[-20])
    return np.exp(lw - logsumexp(lw, axis=0))

def predict(post, n_g, rng, weights=None, flags_g=None, n_draw=8000):
    """n_g: answers per question group in the new review (known without labels); flags_g: how many of them the reviewer flagged.
    Returns draws of (error rate, TPR, TNR) for the whole review, plus weights when flag counts are used."""
    q = post[rng.choice(len(post), n_draw, p=weights)]; mu, L = unpack(q[:, :9]); z = mu + np.einsum("cij,cj->ci", L, rng.normal(size=(n_draw, 3)))
    R = [expit(z + g * q[:, 9:12]) for g in (0, 1)]; n = np.asarray(n_g, float)
    W = sum(n[g] * R[g][:, 0] for g in (0, 1)); C = sum(n[g] * (1 - R[g][:, 0]) for g in (0, 1))
    out = np.c_[W / n.sum(), sum(n[g] * R[g][:, 0] * R[g][:, 1] for g in (0, 1)) / W, sum(n[g] * (1 - R[g][:, 0]) * R[g][:, 2] for g in (0, 1)) / C]
    if flags_g is None: return out, None
    lw = 0
    for g in (0, 1):
        f = np.clip(R[g][:, 0] * R[g][:, 1] + (1 - R[g][:, 0]) * (1 - R[g][:, 2]), 1e-9, 1 - 1e-9); lw = lw + flags_g[g] * np.log(f) + (n[g] - flags_g[g]) * np.log(1 - f)
    return out, np.exp(lw - logsumexp(lw))

def simulate(post, n_g, rng, weights=None, flags=None, n_draw=60000):
    """Version 3: simulate the new review itself. Each draw plays out how many answers are wrong, flagged and approved, and when the
    reviewer has already run, only draws with the observed number of flags per question group are kept. No label is used.
    Returns draws of the rates (th) and of the counts (n_wrong, tp, tn) in the review."""
    q = post[rng.choice(len(post), n_draw, p=weights)]; mu, L = unpack(q[:, :9]); z = mu + np.einsum("cij,cj->ci", L, rng.normal(size=(n_draw, 3)))
    lw, cnt, W, C, A, B = np.zeros(n_draw), np.zeros((n_draw, 3)), 0, 0, 0, 0
    for g in (0, 1):
        n = int(n_g[g])
        if n == 0: continue
        e, a, b = expit(z + g * q[:, 9:12]).T; W, C, A, B = W + n * e, C + n * (1 - e), A + n * e * a, B + n * (1 - e) * b
        if flags is None:
            w = rng.binomial(n, e); tp = rng.binomial(w, a); tn = rng.binomial(n - w, b)
        else:                                            # flags are fixed: split flagged and approved answers into right and wrong
            f = np.clip(e * a + (1 - e) * (1 - b), 1e-9, 1 - 1e-9); k = int(flags[g]); lw += k * np.log(f) + (n - k) * np.log(1 - f)
            tp = rng.binomial(k, np.clip(e * a / f, 0, 1)); miss = rng.binomial(n - k, np.clip(e * (1 - a) / (1 - f), 0, 1)); w = tp + miss; tn = n - k - miss
        cnt += np.c_[w, tp, tn]
    u = None if flags is None else np.exp(lw - logsumexp(lw))
    if u is not None: i = rng.choice(n_draw, 20000, p=u); cnt = cnt[i]; W, C, A, B = W[i], C[i], A[i], B[i]
    return np.c_[W / (W + C), A / W, B / C], cnt
