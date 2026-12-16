"""Step 4. Run Claude as extractor, closed-book extractor, or reviewer. Every call has all tools switched off, so a model
only ever sees its prompt. One call per paper; each result is saved right away, so a stopped run can be resumed.
Usage: python run_claude.py <items.json> <papers dir> <out dir> <role> <model> [picks.json] [workers]
roles: extract, closed, review (picks.json = {item id: option index} to grade)"""
import json, os, re, subprocess, sys, tempfile, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
L = "ABCD"
MAXC = 120000

def block(items, role, picks):
    out = []
    for n, i in enumerate(items, 1):
        f = i["field"] if i["field"] == i["section"] else f"{i['field']} (form section: {i['section']})"
        out.append(f"{n}. Form field: {f}")
        if role.startswith("review"): out.append("   Recorded answer: " + i["options"][picks[i["id"]]].replace("\n", "; "))
        else: out += [f"   {L[k]}. " + o.replace("\n", "; ") for k, o in enumerate(i["options"])]
    return "\n".join(out)

def prompt(items, role, picks, paper):
    h = f"Systematic review: {items[0]['title']}\n\n"
    if role == "extract_abs": paper, role = paper[:2500], "extract"   # title and abstract only: a cheap, weaker pipeline
    if role == "review_abs": paper, role = paper[:2500], "review"     # a careless reviewer that only reads the abstract
    if role == "extract":
        return h + f"PAPER:\n{paper}\n\nYou are extracting data from this paper for the systematic review. For each form field below, choose the option that correctly describes THIS paper.\n\n{block(items, role, picks)}\n\nReply with only a JSON object from question number to letter, such as {{\"1\": \"B\"}}."
    if role == "closed":
        return h + f"The paper is the study labelled \"{items[0]['study']}\" in this review, but its text is not available. For each form field below, choose the option most likely to describe it.\n\n{block(items, role, picks)}\n\nReply with only a JSON object from question number to letter, such as {{\"1\": \"B\"}}."
    if role == "prior":
        return h + f"Some study in this review has the characteristics below, but you are not told which study it is. For each form field, choose the option most likely to be right.\n\n{block(items, role, picks)}\n\nReply with only a JSON object from question number to letter, such as {{\"1\": \"B\"}}."
    if role == "review_closed":
        return h + f"The paper is the study labelled \"{items[0]['study']}\" in this review, but its text is not available. Another reviewer extracted the answers below from it. Decide whether each recorded answer is correct for this study.\n\n{block(items, 'review', picks)}\n\nReply with only a JSON object from question number to \"correct\" or \"incorrect\"."
    return h + f"PAPER:\n{paper}\n\nAnother reviewer extracted the answers below from this paper. Check each recorded answer against the paper and decide whether it is correct for THIS paper.\n\n{block(items, role, picks)}\n\nReply with only a JSON object from question number to \"correct\" or \"incorrect\"."

def call(model, text):
    cmd = ["claude", "-p", "--model", model, "--tools", "", "--no-session-persistence", "--strict-mcp-config", "--setting-sources", "",
           "--system-prompt", "You are a careful systematic review assistant. Follow the requested output format exactly.", "--output-format", "json"]
    t = 0
    while t < 5:
        try:
            r = subprocess.run(cmd, input=text, capture_output=True, text=True, encoding="utf-8", timeout=400, cwd=tempfile.gettempdir())
            d = json.loads(r.stdout)
            if not d.get("is_error"): return d
            err = str(d.get("result"))[:200]
            if "limit" in err or "credits" in err:      # usage limit: wait it out instead of failing
                time.sleep(300); continue
        except Exception as e: err = str(e)[:200]
        t += 1; time.sleep(15 * t)
    return {"error": err}

def main():
    items_f, pdir, out, role, model = sys.argv[1:6]
    picks = json.load(open(sys.argv[6])) if len(sys.argv) > 6 and sys.argv[6] != "-" else None
    workers = int(sys.argv[7]) if len(sys.argv) > 7 else 10
    os.makedirs(out, exist_ok=True)
    g = defaultdict(list)
    for i in json.load(open(items_f, encoding="utf-8")):
        if os.path.exists(f"{pdir}/{i['paper']}.txt") and (picks is None or i["id"] in picks): g[(i["review"], i["paper"])].append(i)

    def one(kv):
        (rv, p), its = kv
        f = f"{out}/{rv}_{p}.json"
        if os.path.exists(f): return "have"
        d = call(model, prompt(its, role, picks, open(f"{pdir}/{p}.txt", encoding="utf-8").read()[:MAXC]))
        if "error" in d: print(p, d["error"], flush=True); return "error"
        m = re.search(r"\{.*\}", d["result"], re.S)
        try: a = json.loads(m.group(0))
        except Exception: return "unparsed"
        res = {}
        for n, i in enumerate(its, 1):
            v = str(a.get(str(n), "")).strip()
            res[i["id"]] = (v.lower() if v.lower() in ("correct", "incorrect") else None) if role.startswith("review") else (L.index(v[0].upper()) if v[:1].upper() in L[:len(i["options"])] and v else None)
        u = d["usage"]
        json.dump(dict(answers=res, model=list(d["modelUsage"]), tokens_in=u["input_tokens"] + u["cache_creation_input_tokens"] + u["cache_read_input_tokens"],
                       tokens_out=u["output_tokens"], cost=d.get("total_cost_usd"), raw=d["result"][:3000]), open(f, "w"))
        return "ok"
    from collections import Counter
    t = time.time()
    with ThreadPoolExecutor(workers) as ex: print(role, model, Counter(ex.map(one, g.items())), round(time.time() - t), "s", flush=True)

if __name__ == "__main__": main()
