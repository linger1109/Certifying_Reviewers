"""Older/newer split inside each non-health field, so both sides have every field."""
import json
d = json.load(open("data/nonhealth_parsed.json", encoding="utf-8")); cut = {"environment": 2023, "social": 2022, "software": 2022}
for n, f in (("bank", lambda r: r["year"] <= cut[r["field"]]), ("test", lambda r: r["year"] > cut[r["field"]])):
    x = [r for r in d if f(r)]; json.dump(x, open(f"data/nonhealth_{n}_parsed.json", "w", encoding="utf-8"), ensure_ascii=False); print(n, len(x))
