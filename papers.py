"""Step 3. Fetch open full text of the included papers from the public PMC archive and save plain text.
Usage: python papers.py <out folder> <items.json> [more items.json]"""
import html, json, os, re, sys, time, urllib.error, urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
H = "https://pmc-oa-opendata.s3.amazonaws.com/"

def get(u):
    for i in range(4):
        try: return urllib.request.urlopen(u, timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
            time.sleep(1 + i)
        except Exception: time.sleep(1 + i)

def to_text(x):
    x = re.sub(r"<ref-list.*?</ref-list>", " ", x, flags=re.S)
    x = re.sub(r"<(xref|ext-link)[^>]*>", "", x)
    x = re.sub(r"</(p|title|tr|caption|sec|abstract|article-title)>", "\n", x)
    x = re.sub(r"</t[dh]>", " | ", x)
    t = html.unescape(re.sub(r"<[^>]+>", " ", x))
    return re.sub(r"[ \t]+", " ", re.sub(r"\n\s*\n+", "\n", t)).strip()

def one(p):
    f = os.path.join(OUT, p + ".txt")
    if os.path.exists(f): return "have"
    b = get(H + f"{p}.1/{p}.1.xml")
    if b is None:
        k = [a for a in re.findall(r"<Key>([^<]+\.xml)</Key>", (get(H + f"?list-type=2&prefix={p}.&max-keys=60") or b"").decode())]
        b = get(H + sorted(k)[-1]) if k else None
    if not b: return "missing"
    x = b.decode("utf-8", "replace")
    t = to_text(x)
    if "<body" not in x or len(t) < 6000: return "no full text"
    open(f, "w", encoding="utf-8").write(t); return "ok"

if __name__ == "__main__":
    OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
    ids = sorted({i["paper"] for f in sys.argv[2:] for i in json.load(open(f, encoding="utf-8"))})
    with ThreadPoolExecutor(8) as ex: print(len(ids), Counter(ex.map(one, ids)))
