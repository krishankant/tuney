import json, re
INTENTS=["order_status","return_request","damaged_item","wrong_item","product_question","cancel_order"]
SYSTEM=("Read the customer's message to an outdoor shop. Reply with only one JSON object with these keys:\n"
'"intent": one of order_status (where is it, delivery), return_request (return, refund or exchange), damaged_item (broken or faulty), wrong_item (received something different), product_question (question about a product), cancel_order (stop an order).\n'
'"order_id": the order number as a string, or null if the message has none.\n'
'"urgency": "high" if the message gives a deadline within days or a safety risk, otherwise "normal".')
def load(p):
    out=[]
    for l in open(p):
        if l.strip():
            i,o,u,m=l.rstrip("\n").split("|",3); assert i in INTENTS and u in "hn"
            out.append((m,{"intent":i,"order_id":None if o=="-" else o,"urgency":{"h":"high","n":"normal"}[u]}))
    return out
def parse(t):
    m=re.search(r"\{.*?\}",t,re.S)
    try: d=json.loads(m.group(0)); return d if isinstance(d,dict) else None
    except Exception: return None
def msgs(m,shots=()):
    r=[{"role":"system","content":SYSTEM}]
    for q,a in shots: r+= [{"role":"user","content":q},{"role":"assistant","content":json.dumps(a)}]
    return r+[{"role":"user","content":m}]
def shots():
    s={}
    for q,a in load("raw/train.txt"): s.setdefault(a["intent"],[]).append((q,a))
    # one id/normal, one no-id, and one urgent, mixed over intents: fixed choice from TRAIN only
    return [s[i][k] for i,k in zip(INTENTS,(0,1,2,7,0,3))]
