import json; from common import *; from collections import Counter
sets={n:load(f"raw/{n}.txt") for n in("train","valid","test")}
for n,s in sets.items():
    print(n,len(s),dict(Counter(a["intent"] for _,a in s)),"high",sum(a["urgency"]=="high" for _,a in s),"no-id",sum(a["order_id"] is None for _,a in s))
    with open(f"data/{n}.jsonl","w") as f:
        for m,a in s: f.write(json.dumps({"messages":msgs(m)+[{"role":"assistant","content":json.dumps(a)}]})+"\n")
def w(t): return set(re.findall(r"[a-z']+",t.lower()))
ov=[(len(w(m)&w(t))/len(w(m)|w(t)),m,t) for m,_ in sets["test"] for t,_ in sets["train"]+sets["valid"]]
print("most similar test/train pairs:"); [print(round(x[0],2),x[1:]) for x in sorted(ov,reverse=True)[:4]]
