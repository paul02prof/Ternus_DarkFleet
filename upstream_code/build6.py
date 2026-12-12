# Lot 6 : modeles srL_ (rangs par mer + rangs locaux + densite) melanges a swapP3, post-traitement rs090x exact.
import sys; WRITE="--write" in sys.argv; sys.argv=["x"]
src=open("/workspace/hack4hack-darkfleet/searel/build3.py").read(); src=src[:src.index("# reference : swapP3_sm")]; exec(src)
parts={"v22":old["v22"],"v23":P1["v23"][:2],"v38":P1["v38"][:2],"v16":P1["v16"][:2]}
O,T=avg([(a,b,1) for a,b in parts.values()])
rs=CLASSES.index("research_survey"); o=[i for i in range(18) if i not in (rs,cm)]
def tight(T,trs=0.09,it=4000):
    tg=sB.copy(); tg[rs]=trs; tg[o]*=(1-tg[rs]-tg[cm])/tg[o].sum(); m=match(T,tg)
    for _ in range(it):
        s=shares(pred(T,wA,m))
        if abs(s[rs]-trs)<0.0004: break
        m[rs]*=np.clip(trs/max(s[rs],1e-9),0.95,1.05)**0.3
        m[o]*=np.clip(np.where(s[o]>0,tg[o]/np.maximum(s[o],1e-9),2.0),0.9,1.1)**0.15
    return m
m0=tight(T); ref=pred(T,wA,m0); labref=np.asarray(CLASSES)[ref]
assert (labref==pd.read_csv(R+"submissions/searel4_swapP3_rs090x_3d6c27b1.csv").label.values).all()
c0,w0=cv2(O,m0); print("rs090x",round(c0,4),round(w0,4))
L={c:stage("srL_"+c) for c in ["v23","v16","v38"]}; L={c:v for c,v in L.items() if v}
print("srL termines:",list(L))
for c,(lo,lt) in L.items():
    print(f"single srL_{c}: cv {mf(y,lo.argmax(1)):.4f} wcv {mfw(y,lo.argmax(1),AW):.4f} | srP_{c}: cv {mf(y,P1[c][0].argmax(1)):.4f} wcv {mfw(y,P1[c][0].argmax(1),AW):.4f}")
cands={}
if L:
    LO=np.mean([v[0] for v in L.values()],0); LT=np.mean([v[1] for v in L.values()],0)
    for a in (0.3,0.5):
        cands[f"P3+L{int(a*100)}"]=((1-a)*O+a*LO,(1-a)*T+a*LT)
    sw={**parts,**L}; cands["swapL"]=avg([(a,b,1) for a,b in sw.values()])
    cands["P3plusL_members"]=avg([(a,b,1) for a,b in list(parts.values())+list(L.values())])
out={}
for name,(Oc,Tc) in cands.items():
    m=tight(Tc); c,w=cv2(Oc,m); p=pred(Tc,wA,m); lab=np.asarray(CLASSES)[p]; d=lab!=labref
    out[name]=dict(cv=round(c,4),wcv=round(w,4),diff=int(d.sum()),moves=pd.Series(labref[d]+" -> "+lab[d]).value_counts().head(5).to_dict(),p=p)
    print(name,out[name]["cv"],out[name]["wcv"],out[name]["diff"],out[name]["moves"])
if WRITE:
    for name,v in out.items():
        lab=np.asarray(CLASSES)[v["p"]]
        csv=pd.DataFrame({"id":v47.id,"label":lab}).to_csv(index=False,lineterminator="\n")
        h=hashlib.sha1(csv.encode()).hexdigest(); fn=R+f"submissions/searel6_{name.replace('+','_')}_rs090_{h[:8]}.csv"; open(fn,"w").write(csv)
        ck=pd.read_csv(fn)
        assert list(ck.columns)==list(Bf.columns) and len(ck)==len(Bf) and (ck.id.astype(str).values==Bf.id.astype(str).values).all()
        assert ck.label.notna().all() and set(ck.label)<=set(CLASSES)
        assert open(fn,"rb").readline()==open(R+"submissions/v47_mpa_llw_B_106_ec34bea4.csv","rb").readline()
        s=shares(v["p"]); sr_=shares(ref)
        print("WROTE",fn.split("/")[-1],h,{CLASSES[i]:f"{sr_[i]*100:.2f}->{s[i]*100:.2f}" for i in range(18) if abs(s[i]-sr_[i])>0.002})
