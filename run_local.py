"""Step 4b. Same prompts as run_claude.py, answered by open-weight models on the local GPU (greedy decoding).
Usage: python run_local.py <items.json> <papers dir> <out dir> <role> <hf model> [picks.json]"""
import json, os, re, sys, time
from collections import Counter, defaultdict
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_claude import L, prompt
MAX_TOK = 10000

items_f, pdir, out, role, name = sys.argv[1:6]
picks = json.load(open(sys.argv[6])) if len(sys.argv) > 6 else None
os.makedirs(out, exist_ok=True)
tok = AutoTokenizer.from_pretrained(name)
kw = dict(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)) if "7B" in name else dict(torch_dtype=torch.bfloat16)
model = AutoModelForCausalLM.from_pretrained(name, device_map="cuda", attn_implementation="sdpa", **kw).eval()
g = defaultdict(list)
for i in json.load(open(items_f, encoding="utf-8")):
    if os.path.exists(f"{pdir}/{i['paper']}.txt") and (picks is None or i["id"] in picks): g[(i["review"], i["paper"])].append(i)
def ask(its, paper):
    """Small models copy a one-answer example and stop, so they get the full list of question numbers instead."""
    q = prompt(its, role, picks, paper); q = q[:q.rindex("\n\nReply with only")]
    word = '"correct" or "incorrect"' if role.startswith("review") else "one option letter"
    return q + f"\n\nAnswer all {len(its)} questions. Reply with only a JSON object with the keys " + ", ".join(f'"{n}"' for n in range(1, len(its) + 1)) + f", each with {word} as its value."
c, t0 = Counter(), time.time()
for (rv, p), its in g.items():
    f = f"{out}/{rv}_{p}.json"
    if os.path.exists(f): c["have"] += 1; continue
    ids = tok(open(f"{pdir}/{p}.txt", encoding="utf-8").read())["input_ids"]
    paper = tok.decode(ids[:MAX_TOK])
    x = tok.apply_chat_template([{"role": "user", "content": ask(its, paper)}], add_generation_prompt=True, return_tensors="pt").to("cuda")
    with torch.no_grad(): y = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=120, do_sample=False, pad_token_id=tok.eos_token_id)
    txt = tok.decode(y[0, x.shape[1]:], skip_special_tokens=True)
    a = dict(re.findall(r'"?(\d+)"?\s*:\s*"?([A-Za-z]+)', txt))
    res = {}
    for n, i in enumerate(its, 1):
        v = a.get(str(n), "")
        res[i["id"]] = (v.lower() if v.lower() in ("correct", "incorrect") else None) if role.startswith("review") else (L.index(v.upper()) if len(v) == 1 and v.upper() in L[:len(i["options"])] else None)
    json.dump(dict(answers=res, model=[name], tokens_in=int(x.shape[1]), tokens_out=int(y.shape[1] - x.shape[1]), cost=0, raw=txt), open(f, "w"))
    c["ok"] += 1
print(role, name, c, round(time.time() - t0), "s", flush=True)
