import sys,random,pickle,traceback,statistics as st
from gpu import *
t00=time.time();QUICK=len(sys.argv)>1;K=.02 if QUICK else 1
rng=random.Random(1);best_mean=lambda v,k=4:float(np.mean(sorted(v)[::-1][:k]))
def stop():return os.path.exists(B+'STOP')
IDX=np.r_[0:20000,40000:50000];ya=yt[:20000];yh=yt[40000:50000]
def quick(F,D,seed,R=8,steps=500,sw=2):
    A=F[:20000];C,s=relax(A,ya,D,R=R,steps=steps,seed=seed);C,s,L=cd(A,ya,D,C,s,sweeps=sw,T=3)
    a=acc(F[20000:30000],yh,D,C).tolist();return best_mean(a),max(a),L.min().item()
NLS=['tanh(%s)','sqrt(%s)','sin(%s)','cbrt(%s)','arctan(%s)','log1p(%s)','sign(%s)','cos(%s)','%s']
TRS=['fft.irfftn(%s)','fft.irfft2(%s)','fft.fftn(%s).real','fft.fft2(%s).real','fft.hfft(%s)']
CHS=['{x}','*fabs(gradient({x}))','*gradient({x})','fabs(gradient({x})[0])','gradient({x})[0]','gradient({x})[1]','X*X','X*X[:,::-1]','X*X[::-1]','{x}-roll({x},1)','fabs({x}-roll({x},2))','*X*gradient(X)','*fabs(gradient(gradient({x})[0]))','cumsum(X,0)','cumsum(X,1)','X>0','X>.5','sort({x})','sort({x},0)','{x}-X.mean()','X*X.T']
GN=['','2','3','4','5','6','7','8','9','15','20','40','99']
def base(g):
    x='X*'+g['g'] if g['g'] else 'X';return g['tr']%(g['nl']%('['+','.join(c.replace('{x}',x) for c in g['ch'])+']'))+'.T'
def expr(g):return base(g)+f"[:{g['i']},:{g['j']}].flat"
CA={}
def getF(g,full=False):
    e=base(g)
    if full:
        F=feats(expr(g));F=F/F.std();return T(F)
    if e not in CA:
        F=np.concatenate([feats(e+'[:14,:14].flat',20000),feats(e+'[:14,:14].flat',10000,40000)])
        if not np.isfinite(F).all():F=None
        else:F=F.reshape(30000,14,14,-1)
        if len(CA)>12:CA.pop(next(iter(CA)))
        CA[e]=F
    F=CA[e]
    if F is None:return None
    F=F[:,:g['i'],:g['j']].reshape(30000,-1)
    if F.std()<1e-6:return None
    return T(np.ascontiguousarray(F/F.std()))
def nw(g):
    k=(e:=base(g));v=np.asarray(eval(e+'[:1,:1].flat',NS,{'X':X[0]}));return v.size*g['i']*g['j']
G0=dict(ch=['{x}','*fabs(gradient({x}))'],g='9',nl='tanh(%s)',tr='fft.irfftn(%s)',i=8,j=6)
# ---------- phase 1
def phase1():
    F=getF(G0);encs=[('',f'**r_[{a}:{a+10}]') for a in(10,11,12,13,14,16)]+[('',f'**r_[{a}:{a+10*k-(k-1)}:{k}]') for a,k in((3,2),(5,2),(11,2),(3,3),(7,3),(9,4))]
    encs+=[('sin(',f'**r_[{a}:{a+10}])') for a in(1,2,3,5)]+[('cos(','**r_[2:12])'),('sin(','*r_[1:11])'),('cos(','*r_[1:11])'),('','**r_[1:11]%97'),('','**r_[1:11]%251'),('','**r_[2:12]%89')]
    if QUICK:encs=encs[:3]
    o=[]
    for e in encs:
        D=dic(e,PR)
        if D is None:log(ph=1,enc=e,err='dic');continue
        r=quick(F,D,0);o.append((r[0],e));log(ph=1,enc=e,alpha='PR',fit=r[0],max=r[1],L=r[2],octets=size(expr(G0),e,144))
    o.sort(reverse=True);top=[e for _,e in o[:4]];d=[];ab={e:[] for e in top}
    for e in top:
        for sd in(1,2,3)[:1 if QUICK else 3]:
            a=quick(F,dic(e,PR),sd)[0];b=quick(F,dic(e,CT),sd)[0];d.append(b-a);ab[e]+=[a,b];log(ph=1,enc=e,seed=sd,PR=a,CT=b)
    m=np.mean(d);se=np.std(d,ddof=1)/len(d)**.5;h3=bool(m>2*se);log(ph=1,H3_ecart=m,se=se,retenu=h3)
    # H2 a temps egal
    D=dic(top[0],PR);dd=[]
    for sd in range(1 if QUICK else 4):
        t=time.time();a=quick(F,D,10+sd)[0];tb=time.time()-t;t=time.time();bb=[];A=F[:20000]
        while time.time()-t<tb:
            C,s,L=cd(A,ya,D,torch.randint(len(D),(8,144),device=dev),torch.full((8,),.1,device=dev),sweeps=6,T=3,tmax=max(.5,tb-(time.time()-t)));bb+=acc(F[20000:],yh,D,C).tolist()
        dd.append(a-best_mean(bb));log(ph=1,H2_relax=a,H2_alea=best_mean(bb),secondes=tb)
    if len(dd)>1:log(ph=1,H2_ecart=np.mean(dd),se=np.std(dd,ddof=1)/len(dd)**.5)
    # H1 : meme variables, poids libres
    Wf=torch.zeros(144,10,device=dev,requires_grad=True);op=torch.optim.Adam([Wf],lr=.02)
    for i in range(3000):
        b=torch.randint(20000,(2048,),device=dev);l=torch.nn.functional.cross_entropy(F[b]@Wf,ya[b]);op.zero_grad();l.backward();op.step()
    log(ph=1,H1_poids_libres_accH=((F[20000:]@Wf).argmax(1)==yh).float().mean().item())
    return top,(CT if h3 else PR)
# ---------- phase 2
LIM=[250,300,400]
def mutate(g,encs):
    g={**g,'ch':list(g['ch'])}
    for _ in range(rng.choice([1,1,2,3])):
        k=rng.choice(['ch','ch','ch','g','nl','tr','ij','ij','enc'])
        if k=='ch':
            m=rng.choice('ard')
            if m=='a' and len(g['ch'])<4:g['ch'].insert(rng.randint(0,len(g['ch'])),rng.choice(CHS))
            elif m=='d' and len(g['ch'])>1:g['ch'].pop(rng.randrange(len(g['ch'])))
            else:g['ch'][rng.randrange(len(g['ch']))]=rng.choice(CHS)
        elif k=='g':g['g']=rng.choice(GN)
        elif k=='nl':g['nl']=rng.choice(NLS)
        elif k=='tr':g['tr']=rng.choice(TRS)
        elif k=='enc':g['enc']=rng.choice(encs)
        else:g['i']=max(2,min(14,g['i']+rng.choice([-2,-1,1,2])));g['j']=max(2,min(14,g['j']+rng.choice([-2,-1,1,2])))
    return g
def fill(g,lim):   # ajuste la decoupe pour remplir la niche sans la depasser
    c=[]
    for i in range(3,15):
        for j in range(3,15):
            if .55<i/j<1.9:
                h={**g,'i':i,'j':j};n=nw1*i*j if (nw1:=g['_c']) else 0;z=size(expr(h),g['enc'],n)
                if lim-25<z<=lim:c.append((z,i,j))
    if not c:return None
    c.sort(reverse=True);z,i,j=rng.choice(c[:4]);return {**g,'i':i,'j':j}
def phase2(encs,keys,dur):
    t=time.time();pop={l:[] for l in LIM};seen=set();n=0
    seeds=[{**G0,'enc':encs[0]},{**G0,'nl':'sqrt(%s)','g':'','enc':encs[0]},{**G0,'nl':'%s','ch':['*X*gradient(X)','X'],'g':'','enc':encs[0]},{**G0,'ch':['{x}','*gradient({x})'],'enc':encs[0]},{**G0,'ch':['{x}','*fabs(gradient({x}))','sort({x})'],'enc':encs[0]},{**G0,'tr':'fft.fftn(%s).real','enc':encs[0]}]
    queue=[(s,l) for s in seeds for l in LIM]
    while time.time()-t<dur and not stop():
        if queue:g,l=queue.pop(0)
        else:
            l=rng.choice(LIM)
            src=pop[l] if rng.random()<.8 else pop[rng.choice(LIM)]
            if not src:continue
            g=mutate(rng.choice(sorted(src,key=lambda v:-v[0])[:6])[1],encs)
        try:
            g['_c']=nw({**g,'i':1,'j':1})
            if g['_c']>8:continue
            if not(size(expr(g),g['enc'],g['_c']*g['i']*g['j'])<=l and size(expr(g),g['enc'],g['_c']*g['i']*g['j'])>l-20):g=fill(g,l)
            if g is None:continue
            key=expr(g)+str(g['enc'])
            if key in seen:continue
            seen.add(key);F=getF(g)
            if F is None:log(ph=2,e=expr(g),err='nan');continue
            r=quick(F,dic(g['enc'],keys),n);z=size(expr(g),g['enc'],F.shape[1]);n+=1
        except Exception as x:
            log(ph=2,e=str(g)[:200],err=repr(x)[:120]);torch.cuda.empty_cache();continue
        pop[l].append((r[0],g,z));log(ph=2,n=n,lim=l,octets=z,fit=r[0],max=r[1],e=expr(g),enc=g['enc'])
        pickle.dump((pop,keys),open(B+'runs/pop.pkl','wb'))
    return pop
# ---------- phases 3 et 4
FULL=slice(0,50000)
def phase3(pop,keys):
    fin={}
    for l in LIM:
        o=[]
        for _,g,z in sorted(pop[l],key=lambda v:-v[0])[:2 if QUICK else 5]:
            F=getF(g,True);D=dic(g['enc'],keys);C,s=relax(F[FULL],yt[FULL],D,R=8,steps=int(1200*K)+20,seed=777);C,s,L=cd(F[FULL],yt[FULL],D,C,s,sweeps=2,T=3)
            m=best_mean(acc(F[50000:55000],yt[50000:55000],D,C).tolist());o.append((m,g,z));log(ph=3,lim=l,octets=z,sel=m,L=L.min().item(),e=expr(g),enc=g['enc']);del F
        o.sort(key=lambda v:-v[0]);fin[l]=o[0]
    pickle.dump((fin,keys),open(B+'runs/fin.pkl','wb'));return fin
def phase4(l,g,z,keys,dur):
    t=time.time();F=getF(g,True);A=F[FULL];y=yt[FULL];D=dic(g['enc'],keys);R=12;gen=torch.Generator(device=dev).manual_seed(l)
    C,s=relax(A,y,D,R=2*R,steps=int(4000*K)+20,seed=l,t1=.03);S0=ce(score(A[:20000],D,C),y[:20000],s[:,None,None]);k=S0.topk(R,largest=False).indices;C,s=C[k],s[k]
    C,s,L=cd(A,y,D,C,s,sweeps=4,T=4,tmax=dur*.4);it=0
    def sv():
        b=L.argmin().item();c=C[b].tolist();p=prog(expr(g),g['enc'],keys,c);assert len(p)==z;open(B+f'runs/final_{l}.py','wb').write(p);a=acc(F[50000:55000],yt[50000:55000],D,C[b:b+1]).item();log(ph=4,lim=l,it=it,octets=len(p),L=L[b].item(),sel=a,train=acc(A,y,D,C[b:b+1]).item(),s=time.time()-t)
    sv()
    while time.time()-t<dur and not stop():
        it+=1;m=torch.rand(C.shape,device=dev,generator=gen)<(.02 if it%2 else .06);C2=torch.where(m,torch.randint(len(D),C.shape,device=dev,generator=gen),C)
        C2,s2,L2=cd(A,y,D,C2,s,sweeps=2,T=3,tmax=max(1,dur-(time.time()-t)))
        u=L2<L;C=torch.where(u[:,None],C2,C);s=torch.where(u,s2,s);L=torch.where(u,L2,L)
        if it%6==0:
            o=L.argsort();C[o[-3:]]=C[o[:3]];s[o[-3:]]=s[o[:3]];L[o[-3:]]=L[o[:3]]
        if it%4==0:sv()
    sv()
if __name__=='__main__':
    log(debut=time.strftime('%F %T'),quick=QUICK)
    encs,keys=phase1();pop=phase2(encs,keys,120 if QUICK else 45*60);fin=phase3(pop,keys)
    if QUICK:rest=60
    else:rest=max(180,(118*60-(time.time()-t00)))
    for i,l in enumerate(LIM):phase4(l,*fin[l][1:],keys,rest/3)
    log(fini=time.strftime('%F %T'),minutes=(time.time()-t00)/60)