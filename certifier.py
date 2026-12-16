"""The certifier. Each past review gives, for one extractor-reviewer pipeline: how many answers were wrong (of n), how many wrong
ones were flagged (true positives) and how many right ones were approved (true negatives). A three-part random-effects binomial
model describes how (error rate, TPR, TNR) vary between reviews; the certificate is its prediction for a review not in the bank.
Fitted by random-walk Metropolis with the review effects integrated out over fixed quasi-random points."""
import numpy as np
from scipy.stats import norm, qmc
from scipy.special import expit, logsumexp, gammaln
S = 128
Z = norm.ppf(np.clip(qmc.Sobol(3, seed=1).random(S), 1e-6, 1 - 1e-6))

def unpack(p):
    """p: (..., 9) = 3 means, 3 log sds, 3 free correlation terms -> mean, lower-triangular factor"""
    mu, sd, c = p[..., :3], np.exp(p[..., 3:6]), np.tanh(p[..., 6:9])
    L = np.zeros(p.shape[:-1] + (3, 3))
    L[..., 0, 0] = 1; L[..., 1, 0] = c[..., 0]; L[..., 1, 1] = np.sqrt(1 - c[..., 0] ** 2)
    L[..., 2, 0] = c[..., 1]; r = np.sqrt(1 - c[..., 1] ** 2); L[..., 2, 1] = c[..., 2] * r; L[..., 2, 2] = r * np.sqrt(1 - c[..., 2] ** 2)
    return mu, L * sd[..., :, None]

def loglik_by_review(p, D):
    """D: (R, 4) = n, wrong, flagged wrong, approved right. Returns (chains, R)."""
    mu, L = unpack(p)
    th = mu[:, None, :] + Z @ np.swapaxes(L, 1, 2)                           # chains, S, 3
    n, w, tp, tn = D.T; r = n - w
    a = np.concatenate([-np.logaddexp(0, -th), -np.logaddexp(0, th)], -1) @ np.stack([w, tp, tn, n - w, w - tp, r - tn])
    return logsumexp(a, axis=1) - np.log(S)

def logprior(p):
    return (-.5 * (p[:, :3] / 2.0) ** 2).sum(1) + (p[:, 3:6] - .5 * np.exp(2 * p[:, 3:6])).sum(1) + np.log(1 - np.tanh(p[:, 6:9]) ** 2 + 1e-12).sum(1)   # sd ~ half-normal(1)

def fit(D, chains=24, warm=2500, keep=400, thin=10, seed=0):
    D = np.asarray(D, float); rng = np.random.default_rng(seed)
    t = D.sum(0); m = np.array([(t[1] + 1) / (t[0] + 2), (t[2] + 1) / (t[1] + 2), (t[3] + 1) / (t[0] - t[1] + 2)])
    p = np.r_[np.log(m / (1 - m)), np.log([.5] * 3), 0, 0, 0] + rng.normal(0, .15, (chains, 9))
    lp = loglik_by_review(p, D).sum(1) + logprior(p); sc, cov, hist, out = .5, np.diag([.04] * 3 + [.06] * 3 + [.1] * 3), [], []
    for i in range(warm + keep * thin):
        if i and i % 100 == 0 and i <= warm: cov = np.cov(np.concatenate(hist[-200:]).T) + 1e-5 * np.eye(9)
        q = p + sc * rng.multivariate_normal(np.zeros(9), cov, chains)
        lq = loglik_by_review(q, D).sum(1) + logprior(q); ok = np.log(rng.random(chains)) < lq - lp
        p = np.where(ok[:, None], q, p); lp = np.where(ok, lq, lp); hist.append(p.copy())
        if i < warm: sc *= np.exp((ok.mean() - .25) / np.sqrt(i / 20 + 1))
        elif (i - warm) % thin == 0: out.append(p.copy())
    x = np.array(out); w = x.var(0, ddof=1).mean(0); b = x.mean(0).var(0, ddof=1)
    return x.reshape(-1, 9), float(np.sqrt(1 + b / w).max())

def new_review(post, rng, weights=None, n_draw=8000, shift=None):
    """Draws of (error rate, TPR, TNR) on the logit scale for a review outside the bank."""
    idx = rng.choice(len(post), n_draw, p=weights); mu, L = unpack(post[idx])
    return mu + np.einsum("cij,cj->ci", L, rng.normal(size=(n_draw, 3)))

def loo_weights(post, D):
    """Importance weights that remove each review from the fitted posterior, so no refit is needed."""
    ll = np.concatenate([loglik_by_review(c, np.asarray(D, float)) for c in np.array_split(post, 40)])
    lw = -ll; lw = np.minimum(lw, np.sort(lw, axis=0)[-20]); w = np.exp(lw - logsumexp(lw, axis=0)); return w

def flag_update(th, n, flagged):
    """Label-free update: how many answers the reviewer flagged in the new review reweights the predicted rates."""
    e, tp, tn = expit(th).T; f = np.clip(e * tp + (1 - e) * (1 - tn), 1e-9, 1 - 1e-9)
    lw = flagged * np.log(f) + (n - flagged) * np.log(1 - f); return np.exp(lw - logsumexp(lw))

def interval(x, w=None, level=.9):
    if w is None: return tuple(np.quantile(x, [(1 - level) / 2, (1 + level) / 2]))
    o = np.argsort(x); c = np.cumsum(w[o]); return x[o][np.searchsorted(c, (1 - level) / 2)], x[o][min(np.searchsorted(c, (1 + level) / 2), len(x) - 1)]
