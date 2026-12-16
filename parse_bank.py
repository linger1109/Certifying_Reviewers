"""Step 1. Parse per-study answers from open-access Cochrane reviews.
Every answer is the text the human reviewers published. Nothing here is written or judged by a model.
Usage: python parse_bank.py <folder with records.json, usable.json, xml/> <out.json>"""
import re, sys, os, json, html

def clean(t):
    t = re.sub(r'<break\s*/>|</p>|</list-item>|</title>', '\n', t)
    t = html.unescape(re.sub(r'<[^>]+>', '', t)).replace('\xa0', ' ').replace('\u2010', '-').replace('\u2011', '-')
    return re.sub(r'\n\s*\n*', '\n', re.sub(r'[ \t]+', ' ', t)).strip()

def key(l): return re.sub(r'\W+', '', re.sub(r'\{.*?\}', '', l)).lower()

def tables(x):
    i = x.find('notes-type="study-characteristics"')
    if i < 0: return {}
    s = x[i:]; j = s.find('Characteristics of excluded studies'); s = s[:j] if j > 0 else s
    out = {}
    for tb in re.findall(r'<table-wrap id="[^"]*".*?</table-wrap>', s, re.S):
        c = re.search(r'<caption>(.*?)</caption>', tb, re.S)
        if not c: continue
        rows = out.setdefault(key(clean(c.group(1))), {'label': clean(c.group(1)), 'rows': []})['rows']
        for tr in re.findall(r'<tr>(.*?)</tr>', tb, re.S):
            td = [clean(q) for q in re.findall(r'<t[dh][^>]*>(.*?)</t[dh]>', tr, re.S)]
            if len(td) >= 2 and td[0] and td[1]: rows.append(td)
    return out

if __name__ == '__main__':
    D, outp = sys.argv[1:]
    recs = {r['pmcid']: r for r in json.load(open(D + '/records.json', encoding='utf-8')) if r.get('pmcid')}
    out = []
    for u in json.load(open(D + '/usable.json')):
        t = tables(open(f"{D}/xml/{u['pmcid']}.xml", encoding='utf-8').read())
        r = recs[u['pmcid']]
        out.append(dict(pmcid=u['pmcid'], year=int(u['year']), date=r.get('firstPublicationDate'), title=u['title'],
                        studies=[dict(key=k, label=v['label'], rows=v['rows'], paper=u['papers'].get(k)) for k, v in t.items()]))
    json.dump(out, open(outp, 'w', encoding='utf-8'), ensure_ascii=False)
    print(len(out), 'reviews')
