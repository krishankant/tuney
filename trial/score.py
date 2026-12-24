import json,math
K=("intent","order_id","urgency"); N=("base-plain300","base-few","tuned","llama3b-plain","llama3b-few"); R={}
print("fields only, extra keys ignored; n=48")
for n in N:
    rows=json.load(open(f"out-{n}.json")); ok=[all((r["got"] or {}).get(k,"?")==r["gold"][k] for k in K) for r in rows]; R[n]=ok
    c=lambda k:sum((r["got"] or {}).get(k,"?")==r["gold"][k] for r in rows)
    hi=sum(r["gold"]["urgency"]=="high" and (r["got"] or {}).get("urgency")=="high" for r in rows); ph=sum((r["got"] or {}).get("urgency")=="high" for r in rows)
    k=sum(ok);p=k/48;z=1.96;d=1+z*z/48;m=(p+z*z/96)/d;h=z*math.sqrt(p*(1-p)/48+z*z/9216)/d
    print(f"{n:14} all3 {k} ({p:.0%}, 95% {m-h:.0%}-{m+h:.0%}) intent {c('intent')} id {c('order_id')} urg {c('urgency')} high caught {hi}/11 (said high {ph}) json {sum(r['got'] is not None for r in rows)}")
for n in N:
    if n!="tuned":
        a=sum(x and not y for x,y in zip(R["tuned"],R[n]));b=sum(y and not x for x,y in zip(R["tuned"],R[n]));t=a+b
        print(f"tuned vs {n}: only tuned right {a}, only other right {b}, exact p={min(1,2*sum(math.comb(t,i) for i in range(min(a,b)+1))/2**t):.4f}")
