"""Step 2b. Split by publication year, then drop bank reviews that are an earlier version of, or share 3+ papers with, a test review."""
import json, re
P = "data/cochrane_parsed.json"
d = [r for r in json.load(open(P, encoding="utf-8")) if sum(bool(s["paper"]) for s in r["studies"]) >= 4]
w = lambda t: set(re.findall(r"[a-z]{4,}", t.lower())) - {"with", "from", "people", "treating", "interventions", "adults", "children"}
pp = lambda r: {s["paper"] for s in r["studies"] if s["paper"]}
bank, test = [r for r in d if r["year"] <= 2022], [r for r in d if r["year"] >= 2023]
keep_t = []
for r in sorted(test, key=lambda r: r["pmcid"]):           # the same rule inside the test set: keep one of each pair
    if not any(len(pp(r) & pp(q)) >= 3 or len(w(r["title"]) & w(q["title"])) / len(w(r["title"]) | w(q["title"])) > .6 for q in keep_t): keep_t.append(r)
drop = [b for b in bank if any(len(pp(b) & pp(t)) >= 3 or len(w(b["title"]) & w(t["title"])) / len(w(b["title"]) | w(t["title"])) > .6 for t in keep_t)]
bank = [b for b in bank if b not in drop]
taken = set().union(*[pp(t) for t in keep_t])
for b in bank:
    for s in b["studies"]:
        if s["paper"] in taken: s["paper"] = None          # no paper is read on both sides
for r in bank + keep_t: r["field"] = "health"
json.dump(bank, open("data/health_bank_parsed.json", "w", encoding="utf-8"), ensure_ascii=False)
json.dump(keep_t, open("data/health_test_parsed.json", "w", encoding="utf-8"), ensure_ascii=False)
print("bank", len(bank), "test", len(keep_t), "dropped from bank", [b["title"][:50] for b in drop], "dropped from test", len(test) - len(keep_t))
