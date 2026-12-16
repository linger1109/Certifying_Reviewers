"""Collect the answers the extractors picked into packs for the reviewers. Identical picks are graded once, and one call never
shows two answers to the same question. Usage: python make_packs.py <items.json> <run dir> <prefix> <extractor dirs...>"""
import glob, json, os, sys
items, run, pre, *ex = sys.argv[1:]
done = set()
for f in glob.glob(f"{run}/packs/*.json"):
    if not os.path.basename(f).startswith(pre): done |= {(k, v) for k, v in json.load(open(f)).items()}
packs = []
for e in ex:
    for f in sorted(glob.glob(f"{run}/{e}/*.json")):
        for k, v in json.load(open(f))["answers"].items():
            if v is None or (k, v) in done: continue
            done.add((k, v))
            for p in packs:
                if k not in p: p[k] = v; break
            else: packs.append({k: v})
os.makedirs(f"{run}/packs", exist_ok=True)
for n, p in enumerate(packs): json.dump(p, open(f"{run}/packs/{pre}{n}.json", "w"))
print(run, pre, [len(p) for p in packs])
