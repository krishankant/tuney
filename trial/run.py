import sys,json,time,urllib.request; from common import *
name,backend,model,ns,adapter=sys.argv[1:6]
S=shots() if ns=="few" else []
if backend=="mlx":
    import mlx.core as mx; from mlx_lm import load as L, generate
    M,tok=L(model,adapter_path=None if adapter=="-" else adapter)
    def ask(m): return generate(M,tok,prompt=tok.apply_chat_template(msgs(m,S),add_generation_prompt=True,enable_thinking=False),max_tokens=300)
else:
    def ask(m):
        b=json.dumps({"model":model,"messages":msgs(m,S),"stream":False,"options":{"temperature":0,"num_predict":300,"num_ctx":2048}}).encode()
        return json.load(urllib.request.urlopen(urllib.request.Request("http://localhost:11434/api/chat",b,{"Content-Type":"application/json"}),timeout=300))["message"]["content"]
T=load("raw/test.txt"); ask(T[0][0]); t0=time.time(); rows=[]
for m,g in T: r=ask(m); rows.append({"msg":m,"gold":g,"raw":r,"got":parse(r)})
dt=(time.time()-t0)/len(T); json.dump(rows,open(f"out-{name}.json","w"),indent=1)
n=len(rows); f=lambda k:sum((r["got"] or {}).get(k,"?")==r["gold"][k] for r in rows)
allc=sum(r["got"]==r["gold"] for r in rows)
print(f"{name:14} valid-json {sum(r['got'] is not None for r in rows)}/{n} intent {f('intent')} order_id {f('order_id')} urgency {f('urgency')} ALL {allc}/{n}  {dt:.2f}s/msg",f"peak {mx.get_peak_memory()/1e9:.2f}GB" if backend=="mlx" else "")
