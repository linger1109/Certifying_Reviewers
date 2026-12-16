"""Step 2. Turn parsed reviews into multiple-choice items whose labels are known by construction.
Right option = what the human reviewers recorded for this paper. Wrong options = what they recorded for the same form
field in other papers of the same review (the most similar ones). Judgement fields use the judgement scale itself.
Usage: python build_items.py <parsed.json> <xml dir> <out.json> <first year> <last year> <n reviews> <papers per review> <questions per paper> [seed]"""
import json, random, re, sys, statistics
from collections import Counter, defaultdict

SKIP = re.compile(r"trial regist|registr|identifier|contact|author|correspond|email|publication|language|reason for exclusion|"
                  r"study name|^id$|^item$|^bias$|^notes$|^study id|acronym|quality rating|conflict|meta-analysis|clinicaltrials", re.I)
ROB = {"low risk": "Low risk", "unclear risk": "Unclear risk", "high risk": "High risk", "low": "Low risk", "unclear": "Unclear risk", "high": "High risk"}
YN = {"yes": "Yes", "no": "No", "unclear": "Unclear"}
STOP = set("the a an of and or in to for with by on at was were is are from as not".split())

def scrub(t):
    t = re.sub(r"\b(NCT\d+|ISRCTN\d+|ACTRN\d+|ChiCTR[\w-]+|KCT\d+|CTRI\S+|PACTR\d+|UMIN\w+|EUCTR\S+|DRKS\d+|IRCT\w+|JPRN\S+)", "[registration number]", t)
    return re.sub(r"https?://\S+|www\.\S+", "[link]", t).strip()

NR = re.compile(r"^(n/?r|n/?s|n/?a|no|none|(none|nothing) (specified|given|mentioned|noted)|none (stated|reported|described)|unclear|unknown|no (details|information|data)\b.*|not (noted|defined|recorded|stated|reported|described|specified|available|applicable|given|provided|mentioned|clear)\b.*)$")
def canon(t):
    """Spelling, plural and 'not reported' variants collapse to one form, so reworded copies are not used as wrong answers."""
    t = t.lower().strip(" .;,\n")
    if NR.match(t): return "notreported"
    t = re.sub(r"randomi[sz]ed[- ]controlled[- ]trial|\brcts?\b", "rct", t)
    t = re.sub(r"(\w)is(e|ed|ing|ation)\b", r"\1iz\2", t).replace("aemia", "emia").replace("paed", "ped").replace("our ", "or ").replace("centre", "center")
    return re.sub(r"(?<=\w{3})s\b", "", t)
def toks(t): return [w.strip(".") for w in re.findall(r"[a-z0-9.]+", canon(t)) if w not in STOP and w.strip(".")]
def nums(t): return set(w for w in toks(t) if w[0].isdigit())
def jac(a, b):
    a, b = set(toks(a)), set(toks(b)); return len(a & b) / len(a | b) if a | b else 0.0
_E = {}
def emb(t):
    """Fixed text-similarity vector (a small sentence encoder, not a judge): only used to throw out near-copies."""
    import torch
    if "m" not in _E:
        from transformers import AutoModel, AutoTokenizer
        n = "sentence-transformers/all-MiniLM-L6-v2"
        _E["m"] = (AutoTokenizer.from_pretrained(n), AutoModel.from_pretrained(n).eval())
    if t not in _E:
        tok, m = _E["m"]
        with torch.no_grad():
            x = tok(canon(t), return_tensors="pt", truncation=True, max_length=256)
            h = m(**x).last_hidden_state[0].mean(0)
        _E[t] = (h / h.norm()).numpy()
    return _E[t]
def same(a, b):
    """True when b might be a reworded or partial copy of a. Errs on the side of calling two answers the same."""
    A, B = set(toks(a)), set(toks(b))
    if not A or not B or A == B: return True
    na, nb = nums(a), nums(b)
    if na and nb and not (na <= nb or nb <= na):
        try:                                          # 36.2 vs 36.3 is rounding, not a different answer
            if len(na) == len(nb) == 1 and abs(float(min(na)) - float(min(nb))) <= .02 * max(float(min(na)), 1): return True
        except ValueError: pass
        return False
    if len(A & B) / min(len(A), len(B)) >= .7: return True
    return float(emb(a) @ emb(b)) >= .7

def fields(rows):
    """{(section, field): answer}; labelled lines inside a cell become their own fields."""
    out, sec = {}, "Characteristics"
    for row in rows:
        name, val = row[0].replace("\u2028", " ").strip(), row[1].replace("\u2028", "\n").strip()
        v = val.lower().strip(" .")
        if v in ROB and ("bias" in name.lower() or "conceal" in name.lower() or "blind" in name.lower() or "random" in name.lower()):
            out[("Risk of bias judgement", name)] = ROB[v]; continue
        if v in YN and name.endswith("?"):
            out[("Quality judgement", name)] = YN[v]; continue
        if "judgement" in v: continue
        subs, cur = {}, None
        for line in val.split("\n"):
            m = re.match(r"^\W*([A-Z][^:.;?]{2,60}):\s*(.*)", line)
            if m: cur = m.group(1).strip(); subs[cur] = m.group(2).strip()
            elif cur: subs[cur] += "\n" + line.strip()
        if len(subs) >= 2:
            for k, a in subs.items(): out[(name, k)] = a.strip()
        else: out[(name, name)] = val
    return {k: scrub(a) for k, a in out.items() if a and len(a) <= 700 and "quote" not in a.lower() and not SKIP.search(k[1])}

def qtype(sec, answers):
    if "judgement" in sec: return "judgement"
    if sum(bool(re.match(r"^(n\s*=\s*)?[~≈]?[\d,. ]+(participants|patients|children|women|people)?$", a, re.I)) for a in answers) >= .6 * len(answers): return "number"
    w = statistics.median(len(a.split()) for a in answers)
    return "category" if w <= 4 else "short text" if w <= 15 else "long text"

def items_for_review(r, n_papers, n_q, rng):
    F = {s["key"]: fields(s["rows"]) for s in r["studies"]}
    by = defaultdict(dict)
    for k, fs in F.items():
        for q, a in fs.items(): by[q][k] = a
    need = max(5, int(.3 * len(F)))
    qs = {q: qtype(q[0], list(v.values())) for q, v in by.items() if len(v) >= need}
    papers = [s for s in r["studies"] if s["paper"]]; rng.shuffle(papers)
    seen, out, used = set(), [], 0
    for s in papers:
        if used >= n_papers: break
        if s["paper"] in seen: continue
        cand = defaultdict(list)
        for q, t in qs.items():
            a = by[q].get(s["key"])
            if not a: continue
            if t == "judgement":
                scale = ["Yes", "No", "Unclear"] if "Quality" in q[0] else ["Low risk", "Unclear risk", "High risk"]
                if len(set(by[q].values())) < 2: continue
                opts = scale[:]
            else:
                # Wrong options cluster around a random similar answer, not around the right one, so that the right answer
                # is not recognisable as the option most like the others.
                pool = [b for k, b in by[q].items() if k != s["key"] and not same(a, b)]
                near = lambda c, b: jac(c, b) - .3 * abs(len(c) - len(b)) / max(len(c), len(b))
                if not pool: continue
                ds = [rng.choice(sorted(pool, key=lambda b: -near(a, b))[:5])]
                for b in sorted(pool, key=lambda b: -near(ds[0], b)):
                    if len(ds) == 3: break
                    if not any(same(b, d) for d in ds): ds.append(b)
                if len(ds) < 3: continue
                opts = [a] + ds; rng.shuffle(opts)
            cand[t].append(dict(section=q[0], field=q[1], type=t, options=opts, gold=opts.index(a)))
        pick, types = [], sorted(cand); rng.shuffle(types)
        for t in types: rng.shuffle(cand[t])
        while len(pick) < n_q and any(cand.values()):
            for t in types:
                if cand[t] and len(pick) < n_q and not (t == "judgement" and any(p["type"] == t for p in pick)): pick.append(cand[t].pop())
                elif t == "judgement": cand[t] = []
        if len(pick) < 3: continue
        seen.add(s["paper"]); used += 1
        for i, it in enumerate(pick):
            out.append(dict(id=f"{r['pmcid']}|{s['paper']}|{i}", review=r["pmcid"], year=r["year"], title=r["title"], study=s["label"], paper=s["paper"], **it))
    return out

if __name__ == "__main__":
    src, xml, outp, y0, y1, nr, npap, nq = sys.argv[1:9]
    rng = random.Random(int(sys.argv[9]) if len(sys.argv) > 9 else 598)
    revs = [r for r in json.load(open(src, encoding="utf-8")) if int(y0) <= r["year"] <= int(y1) and sum(bool(s["paper"]) for s in r["studies"]) >= 4]
    revs.sort(key=lambda r: r["pmcid"]); rng.shuffle(revs)
    out, n = [], 0
    for r in revs:
        it = items_for_review(r, int(npap), int(nq), rng)
        if len({i["paper"] for i in it}) >= 4: out += it; n += 1
        if n >= int(nr): break
    json.dump(out, open(outp, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print(n, "of", len(revs), "reviews;", len({i["paper"] for i in out}), "papers;", len(out), "items;", Counter(i["type"] for i in out))
