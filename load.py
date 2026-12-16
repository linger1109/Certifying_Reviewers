import glob, json
from functools import lru_cache
SETS = ["health_bank", "nonhealth_bank", "nonhealth_test", "health_test"]
EX = ["extract_abs_haiku", "extract_haiku", "extract_sonnet", "extract_qwen3B"]
@lru_cache(None)
def items(s): return {i["id"]: i for i in json.load(open(f"data/items_{s}.json", encoding="utf-8"))}
@lru_cache(None)
def answers(s, run):
    a = {}
    for f in glob.glob(f"outputs/main/{s}/{run}/*.json"): a.update({k: v for k, v in json.load(open(f))["answers"].items() if v is not None})
    return a
@lru_cache(None)
def verdicts(s, rev):
    """{(item, option): True if flagged as wrong}"""
    out = {}
    for f in glob.glob(f"outputs/main/{s}/packs/*.json"):
        b = f.replace("\\", "/").split("/")[-1][:-5]; P = json.load(open(f))
        for k, v in answers(s, f"{rev}/{b}").items(): out[(k, P[k])] = v == "incorrect"
    return out
@lru_cache(None)
def field_of():
    f = {}
    for n in ("health_bank", "health_test", "nonhealth_bank", "nonhealth_test"):
        for r in json.load(open(f"data/{n}_parsed.json", encoding="utf-8")): f[r["pmcid"]] = r["field"]
    return f
def counts(s, ex, rev, keep=lambda i: True):
    """{review: [n, wrong, flagged wrong, approved right]} for one pipeline"""
    I, E, V, out = items(s), answers(s, ex), verdicts(s, rev) if rev != "approve_all" else None, {}
    for k, o in E.items():
        if not keep(I[k]): continue
        if V is not None and (k, o) not in V: continue
        fl = False if V is None else V[(k, o)]; w = o != I[k]["gold"]; c = out.setdefault(I[k]["review"], [0, 0, 0, 0])
        c[0] += 1; c[1] += w; c[2] += w and fl; c[3] += (not w) and not fl
    return out
