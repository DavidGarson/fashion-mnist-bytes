import numpy as np,torch,gzip,os,json,time,sys,random,hashlib,re
from multiprocessing import Pool
B=os.environ.get('FDIR','.')+'/';dev=os.environ.get('DEV','cuda');SC=float(os.environ.get('SC','1'));Q=int(os.environ.get('Q','1'))  # SC: echelle des durees, Q: diviseur d'images (repetition)
T0=time.time();os.makedirs(B+'out',exist_ok=True);F_=torch.nn.functional
def log(**k):
    k={'t':round(time.time()-T0),**k};s=json.dumps(k,default=float);print(s,flush=True);open(B+'out/log.jsonl','a').write(s+'\n')
X=np.frombuffer(gzip.open(B+'data/train-images-idx3.gz').read(),np.uint8,offset=16).reshape(-1,28,28);Y=np.frombuffer(gzip.open(B+'data/train-labels-idx1.gz').read(),np.uint8,offset=8).astype(np.int64)
P=np.random.default_rng(0).permutation(60000);P=P[np.r_[0:30000,40000:60000,30000:40000]];X,Y=X[P],Y[P]
# 0-40000 entrainement, 40000-50000 TRI3, 50000-55000 SEL3, 55000-60000 CONF3 (jamais lu ici)
nA,nE=40000//Q,30000//Q;IA=np.arange(nA);IE=np.arange(nE);IH=np.arange(40000,40000+10000//Q);IS=np.arange(50000,55000) if Q==1 else np.arange(30000,31000)  # une repetition ne lit pas SEL3
NS={};exec('from numpy import*',NS)
_w=np.full(28,2.);_w[[0,27]]=1;NS['U_']=_w[:,None]*np.exp(2j*np.pi*np.outer(np.arange(28),np.arange(14))/54);NS['V_']=np.exp(2j*np.pi*np.outer(np.arange(28),np.arange(6))/28)
def _f(a):
    pre,e,idx,sh=a;cp=compile(pre,'p','exec');c=compile(e,'e','eval');r=[]
    with np.errstate(all='ignore'):
        for i in idx:
            x=X[i]/255.
            if sh:x=np.roll(x,[(0,1),(0,-1),(1,0),(-1,0)][(i*7+sh)%4],(0,1))
            n=dict(NS,X=x);exec(cp,n);r.append(np.asarray(eval(c,n),np.float32).ravel())
    return np.array(r)
def feats(pre,e,idx,sh=0):return np.concatenate(POOL.map(_f,[(pre,e,idx[i:i+400],sh) for i in range(0,len(idx),400)]))
CT=[c for c in range(1,128) if c not in(10,13,34,92)];L1=[c for c in range(1,256) if c not in(10,13,34,92)];AL={'CT':CT,'L1':L1}
def dic(al,r):
    with np.errstate(all='ignore'):D=(np.array(AL[al])[:,None]**np.arange(r,r+10)).astype(float)
    return torch.tensor(D/D.std(),dtype=torch.float32,device=dev)
# --- recettes et texte des programmes
O=[f'[maximum(0,cos(k)*V+sin(k)*V[::-1])for k in r_[:{n}]]' for n in(2,3,4)]+[f'[abs(cos(k)*V+sin(k)*V[::-1])for k in r_[:{n}]]' for n in(2,3)]+['[G*roll(G,k)for k in r_[1:4]]','[G*roll(G,k*28)for k in r_[1:4]]','[G*roll(G,k*9)for k in r_[1:5]]']
BL=[(e,'2') for e in('X','sort(X)','sort(X,0)','sort(X)[:,::-1]*X','X*X[:,::-1]','X*X[::-1]','cumsum(X,1)','cumsum(X,0)','X>0','sort(X)[:,::-1]','X-roll(X,3)','X-roll(X,84)')]
BL+=[(e,'p') for e in('G','V','cumsum(G,2)','cumsum(G,1)','sort(G)','sort(G,1)','G*X','G*G[::-1]','G*G[:,:,::-1]','G*G[:,::-1]','maximum(0,V)','minimum(0,V)','G*G','cumsum(V,2)','cumsum(V,1)','sort(V)','sort(V,1)')]
BL+=[(e,'m') for e in('gradient(G)','abs(gradient(G))','gradient(V)','abs(gradient(V))','abs(gradient(G*G))','abs(gradient(cumsum(G,2)))','abs(gradient(sort(G)))',*O)]
KI=dict(BL);NM={}
sub=lambda s,a,b:re.sub(rf'\b{a}\b',b,s)
def corps(it):   # listes de cartes -> (prefixe, expression) la plus courte
    j=' '.join(it);g=len(re.findall(r'\bG\b',j));v=len(re.findall(r'\bV\b',j));op=[]
    two=[e for e in it if KI[e]=='2'];pa=sorted([e for e in it if KI[e]=='p'],key=lambda e:e!='G');mu=[e for e in it if KI[e]=='m']
    dv=[('',{})];gr='X*0+gradient(X)' if 'cos' in j else 'gradient(X)'   # tableau requis pour les rotations
    if g and v:dv=[(f'G=abs(V:={gr});',{}),(f'V={gr};',{'G':'abs(V)'})]
    elif g:dv=[('G=abs(gradient(X));',{})]+([('',{'G':'abs(gradient(X))'})] if g==1 else [])
    elif v:dv=[(f'V={gr};',{})]+([('',{'V':'gradient(X)'})] if v==1 else [])
    if g>1 and 'G' in pa:dv.append(('',{'1':f'G:=abs(V:={gr})' if v else 'G:=abs(gradient(X))'}))
    for pre,m in dv:
        def f(e,flat=0):
            if '1' in m:
                if e=='G':return f"({m['1']})" if flat else m['1']
                return e
            for a,b in m.items():e=sub(e,a,b)
            return e
        L=[f(e) for e in two]+['*'+f(e,1) for e in pa]+['*vstack('+f(e)+')' for e in mu]
        if '1' in m and mu and not pa:continue
        op.append((pre,'['+','.join(L)+']',two+pa+mu,0))
        if len(two)%2==0:op.append((pre,'['+','.join([f'[{two[i]},{two[i+1]}]' for i in range(0,len(two),2)]+[f(e) for e in pa]+['*'+f(e) for e in mu])+']',two+pa+mu,1))
    return min(op,key=lambda o:len(o[0])+len(o[1]))
def nmap(it):return sum(NM[e] for e in it)
def rec(it,i,j,al='L1',r=13,tr='irfftn'):
    pre,l,od,pr=corps(it);return dict(it=list(it),od=od,pr=pr,i=i,j=j,al=al,r=r,pre=pre,e=f'fft.{tr}(cbrt({l})).T[:{i},:{j}].flat',N=i*j*nmap(it))
def texte(c,w=b''):
    h,q=(b'#coding:l1\n',(b'[*map(ord,"',b'")]')) if c['al']=='L1' else (b'',(b'[*b"',b'"]'))
    return h+b'from numpy import*;'+c['pre'].encode()+b'p=argmax('+q[0]+w+q[1]+f"**c_[{c['r']}:{c['r']+10}]@{c['e']})".encode()
def oct(c):return len(texte(c))+c['N']
TA=dict(al='CT',r=12,pre='',e='fft.irfftn(cbrt([X,*fabs(gradient(X)),sort(X)])).T[:8,:5].flat',N=160,it=['temoin A'],i=8,j=5)
TB=dict(al='CT',r=12,pre='',e='fft.irfftn(cbrt(vstack([[X,sort(X),sort(X,0),sort(X)[:,::-1]*X],G:=fabs(gradient(X)),*fabs(gradient(G)),G*G[::-1],*gradient(G),cumsum(G,2)]))).T[:9,:4].flat',N=792,it=['temoin B'],i=9,j=4)
# --- optimisation (cibles souples T : (n,10))
oh=lambda y:F_.one_hot(torch.tensor(y,device=dev),10).float()
def relax(F,D,T,R=6,steps=500,seed=0,lr=.1,t1=.05,bs=2048):
    g=torch.Generator(device=dev).manual_seed(seed);n,N=F.shape
    th=(torch.randn(R,N,len(D),device=dev,generator=g)*.3).requires_grad_();ls=torch.full((R,),-1.,device=dev,requires_grad=True);op=torch.optim.Adam([th,ls],lr=lr)
    for i in range(steps):
        t=t1**(i/steps);b=torch.randint(n,(min(bs,n),),device=dev,generator=g);Z=torch.einsum('nj,rjk->rnk',F[b],torch.softmax(th/t,-1)@D)*ls.exp()[:,None,None]
        l=(torch.logsumexp(Z,-1)-(T[b]*Z).sum(-1)).mean(-1).sum();op.zero_grad();l.backward();op.step()
    return th.argmax(-1).detach(),ls.exp().detach()
@torch.no_grad()
def cd(F,D,T,C,s,sweeps=1,K=4,g=None,tmax=1e9):
    n,N=F.shape;R=len(C);C=C.clone();s=s.clone();r=torch.arange(R,device=dev);TL=F.T@T/n;t0=time.time();lse=lambda S:torch.logsumexp(S,-1).mean(-1)
    for sw in range(sweeps+1):
        S=torch.einsum('nj,rjk->rnk',F,D[C]);lin=torch.einsum('jk,rjk->r',TL,D[C])
        for _ in range(8):
            p=torch.softmax(S*s[:,None,None],-1);m=(p*S).sum(-1);v=((p*S*S).sum(-1)-m*m).mean(-1);s=s-((m.mean(-1)-lin)/(v+1e-9)).clamp(-.5*s,.5*s)
        L=lse(S*s[:,None,None])-s*lin
        if sw==sweeps:break
        for q,j in enumerate(torch.randperm(N,generator=g).tolist()):
            f=F[:,j];p=torch.softmax(S*s[:,None,None],-1);gr=(torch.einsum('n,rnk->rk',f,p)/n-TL[j])*s[:,None];A=p*f[None,:,None]
            H=(torch.diag_embed((A*f[None,:,None]).sum(1))-A.transpose(1,2)@A)/n*(s*s)[:,None,None];E=D[None]-D[C[:,j]][:,None]
            c=(E*gr[:,None]).sum(-1)+.5*((E@H)*E).sum(-1);c[r,C[:,j]]=1e9;top=c.topk(K,largest=False).indices;dl=D[top]-D[C[:,j]][:,None]
            bl=L.clone();bi=C[:,j].clone();bd=torch.zeros(R,10,device=dev)
            for k in range(K):
                d=dl[:,k];l=lse((S+f[None,:,None]*d[:,None])*s[:,None,None])-s*(lin+d@TL[j]);u=l<bl-1e-7;bl=torch.where(u,l,bl);bi=torch.where(u,top[:,k],bi);bd=torch.where(u[:,None],d,bd)
            S+=f[None,:,None]*bd[:,None];lin=lin+bd@TL[j];C[:,j]=bi;L=bl
            if q%40==39:
                L.sum().item()
                if time.time()-t0>tmax:break
    return C,s,L
@torch.no_grad()
def acc(F,D,C,y):return (torch.einsum('nj,rjk->rnk',F,D[C]).argmax(-1)==torch.tensor(y,device=dev)).float().mean(-1)
def gpu(*A):
    A=[torch.tensor(a,device=dev) for a in A];s=A[0][:20000].std();return [a/s for a in A]
# --- professeur : deux plis, chacun etiquette ce que l'autre a vu
def prof():
    nn=torch.nn;xt=torch.tensor(X[:50000],device=dev).float()/255;yt=torch.tensor(Y[:50000],device=dev);out=[]
    for k in(0,1):
        torch.manual_seed(50+k);bl=lambda a,b,s=1:nn.Sequential(nn.Conv2d(a,b,3,s,1,bias=False),nn.BatchNorm2d(b),nn.ReLU(True))
        net=nn.Sequential(bl(1,32),bl(32,64,2),bl(64,96),nn.Dropout(.2),bl(96,160,2),bl(160,192),nn.AdaptiveAvgPool2d(2),nn.Flatten(),nn.Dropout(.4),nn.Linear(768,10)).to(dev);id=torch.arange(k,nA,2,device=dev)
        ep=18 if Q==1 else 1;op=torch.optim.SGD(net.parameters(),lr=.1,momentum=.9,weight_decay=5e-4,nesterov=True);sc=torch.optim.lr_scheduler.OneCycleLR(op,.2,total_steps=ep*-(-len(id)//250))
        for e in range(ep):
            for b in id[torch.randperm(len(id),device=dev)].split(250):
                x=torch.roll(xt[b],torch.randint(-1,2,(2,)).tolist(),(1,2));l=F_.cross_entropy(net(x[:,None]),yt[b],label_smoothing=.05);op.zero_grad();l.backward();op.step();sc.step()
        net.eval()
        with torch.no_grad():out.append(torch.cat([net(xt[i:i+500,None]).softmax(-1) for i in range(0,50000,500)]))
        h=torch.tensor(IH,device=dev);log(prof=k,tri=(out[k][h].argmax(-1)==yt[h]).float().mean().item())
    p=(out[0]+out[1])/2;i=torch.arange(nA,device=dev);p[:nA]=torch.where((i%2==0)[:,None],out[1][:nA],out[0][:nA]);return p
# --- exploration
def blocs():
    CA={};id=np.r_[IE,IH];pre='V=X*0+gradient(X);G=abs(V)'
    for e,_ in BL:
        a=feats(pre,f'ascontiguousarray(tensordot(cbrt((array({e})*1.).reshape(-1,28,28))@U_,V_,(1,0)).transpose(1,2,0)).view(float)/99',id);k=a.shape[1]//168;NM[e]=k
        CA[e]=torch.tensor(a.reshape(len(id),14,6,k,2),device=dev).half()
    log(cartes=sum(NM.values()),blocs=len(BL));return CA
def mix(c):   # irfftn exact a partir du cache complexe : dephasage le long de l'axe des cartes
    Z=torch.cat([CA[e][:,:c['i'],:c['j']].float() for e in c['od']],3);M=Z.shape[3];k=np.arange(M)
    h=np.outer(k,k)/M if not c['pr'] else np.outer(k//2,k//2)/(M//2)+np.outer(k%2,k%2)/2
    h=torch.tensor(2*np.pi*h,dtype=torch.float32,device=dev);return (Z[...,0]@h.cos()-Z[...,1]@h.sin()).reshape(len(Z),-1)
def ev(c,seed,R=6,steps=500,sweeps=1):
    F=mix(c);F/=F[:nE].std();D=DD(c['al'],c['r'])
    C,s=relax(F[:nE],D,TE,R=R,steps=steps,seed=seed)
    if sweeps:C,s,L=cd(F[:nE],D,TE,C,s,sweeps=sweeps,K=3)
    return acc(F[nE:],D,C,Y[IH]).mean().item()
_D={}
def DD(al,r):
    if (al,r) not in _D:_D[al,r]=dic(al,r)
    return _D[al,r]
def explore(nom,lims,base,dur,kmax,**kw):
    pop={};t0=time.time();n=0;rr=random.Random(len(nom)+7)
    def taille(it,al,r):   # decoupe au hasard qui remplit la limite
        lim=rr.choice(lims);o=[]
        for i in range(3,15):
            for j in range(2,7):
                c=rec(it,i,j,al,r)
                if lim-(18 if lim<400 else 45)<=oct(c)<=lim and i>=j:o.append(c)
        return rr.choice(o) if o else None
    def cle(c):return (tuple(c['it']),c['i'],c['j'],c['al'],c['r'])
    def top(lim,k):return sorted([v for v in pop.values() if oct(v[0])<=lim],key=lambda v:-np.mean(v[1])+.003/len(v[1]))[:k]
    file=[b for b in base]
    while time.time()-t0<dur*60*SC and not os.path.exists(B+'STOP'):
        if file:c=taille(*file.pop(0))
        elif rr.random()<.15:   # nouvelle graine pour un des meilleurs : limite l'effet de chance
            v=rr.choice(top(rr.choice(lims),6));v[1].append(ev(v[0],1000+len(v[1]),**kw));log(vol=nom,redo=1,acc=np.mean(v[1]),n=len(v[1]),octets=oct(v[0]),it=v[0]['it'],i=v[0]['i'],j=v[0]['j'],r=v[0]['r'],al=v[0]['al']);continue
        else:
            q=rr.choice(top(rr.choice(lims),10))[0];it=list(q['it']);al,r=q['al'],q['r'];u=rr.random()
            for _ in range(rr.choice([1,1,2])):
                u=rr.random()
                if u<.35 and len(it)<kmax:it.append(rr.choice([e for e,_ in BL if e not in it]))
                elif u<.6 and len(it)>1:it.remove(rr.choice(it))
                elif u<.85:it[rr.randrange(len(it))]=rr.choice([e for e,_ in BL if e not in it])
                elif u<.94 and len(it)>1:a,b=rr.sample(range(len(it)),2);it[a],it[b]=it[b],it[a]
                else:al,r=rr.choice([('L1',13),('L1',13),('L1',12),('L1',15),('CT',12)])
            c=taille(it,al,r)
        if c is None or cle(c) in pop:continue
        try:a=ev(c,n,**kw)
        except torch.cuda.OutOfMemoryError:torch.cuda.empty_cache();continue
        n+=1;pop[cle(c)]=[c,[a]];log(vol=nom,n=n,acc=a,octets=oct(c),N=c['N'],it=c['it'],i=c['i'],j=c['j'],r=c['r'],al=c['al'])
    f=top(max(lims),8)   # deux nouvelles graines pour les huit meilleurs, puis trois finalistes
    for v in f:v[1]=[ev(v[0],5000+k,**kw) for k in range(2 if Q==1 else 1)]
    f=sorted(f,key=lambda v:-np.mean(v[1]))
    for v in f:log(vol=nom,tete=np.mean(v[1]),octets=oct(v[0]),it=v[0]['it'],i=v[0]['i'],j=v[0]['j'],r=v[0]['r'],al=v[0]['al'])
    return [v[0] for v in f]
# --- hypotheses, graines appariees
def hyp(nom,c,PT,seeds,R,steps):
    def run(c,F,H,T):
        D=DD(c['al'],c['r']);o=[]
        for sd in seeds:
            C,s=relax(F,D,T,R=R,steps=steps,seed=300+sd);C,s,_=cd(F,D,T,C,s,K=3);o.append(acc(H,D,C,Y[IH]).mean().item())
        return np.array(o)
    F,H,S=gpu(feats(c['pre'],c['e'],IA),feats(c['pre'],c['e'],IH),feats(c['pre'],c['e'],IA,sh=1));T=oh(Y[IA]);b=run(c,F,H,T);res={};log(vol=nom,hyp='base',acc=b.mean(),octets=oct(c))
    def note(h,a,**k):
        d=a-b;se=d.std(ddof=1)/len(d)**.5 if len(d)>1 else 9;res[h]=float(d.mean()) if d.mean()>2*se and d.mean()>0 else 0.;log(vol=nom,hyp=h,gain=d.mean(),se=se,retenu=res[h]>0,**k)
    note('H1 decalages',run(c,torch.cat([F,S]),H,torch.cat([T,T])));del S
    note('H2 professeur',run(c,F,H,.5*T+.5*PT[:nA]))
    if len(c['it'])>1:
        for r in(12,14,15):
            if r!=c['r']:note(f'H4 r={r}',run({**c,'r':r},F,H,T))
    return res
def applique(c,res):
    c=dict(c);r=[k for k in res if k[:2]=='H4' and res[k]]
    if r:c['r']=int(max(r,key=res.get).split('=')[1])
    return c
# --- finalistes : 50 000 images, choix sur SEL3
def donnees(c,res,PT):
    I=np.r_[IA,IH];A=[feats(c['pre'],c['e'],I)];T=oh(Y[I])
    if res.get('H2 professeur'):T=.5*T+.5*PT[torch.tensor(I,device=dev)]
    if res.get('H1 decalages'):A.append(feats(c['pre'],c['e'],I,sh=1));T=torch.cat([T,T])
    F,S=gpu(np.concatenate(A),feats(c['pre'],c['e'],IS));return F,S,T
def finale(nom,cs,PT,R,steps):
    o=[]
    for c,res in cs:
        F,S,T=donnees(c,res,PT);D=DD(c['al'],c['r']);a=[];Z=[]
        for sd in(0,1):
            C,s=relax(F,D,T,R=R,steps=steps,seed=900+sd,t1=.03);C,s,L=cd(F,D,T,C,s,sweeps=2);a+=acc(S,D,C,Y[IS]).tolist();Z.append((C,s,L))
        C,s,L=[torch.cat(z) for z in zip(*Z)];k=L.topk(min(4,len(L)),largest=False).indices;o.append((float(np.mean(a)),c,(C[k],s[k],L[k]),res));log(vol=nom,hyps=[h for h in res if res[h]],final=np.mean(a),sd=np.std(a),octets=oct(c),it=c['it'],i=c['i'],j=c['j'],r=c['r'],al=c['al'],e=c['e'],pre=c['pre'])
        del F,S,T;torch.cuda.empty_cache() if dev=='cuda' else 0
    return o
def longue(nom,c,Z,res,PT,dur):
    F,S,T=donnees(c,res,PT);D=DD(c['al'],c['r']);C,s,L=Z;g=torch.Generator().manual_seed(9);t0=time.time();n=0;L0=L.min().item()
    while time.time()-t0<dur*60*SC and not os.path.exists(B+'STOP'):
        n+=1;m=torch.rand(C.shape,generator=g).to(dev)<(.02 if n%2 else .05);C2=torch.where(m,torch.randint(len(D),C.shape,generator=g).to(dev),C);C2,s2,L2=cd(F,D,T,C2,s,g=g,tmax=dur*60*SC-(time.time()-t0)+5);u=L2<L;C=torch.where(u[:,None],C2,C);s=torch.where(u,s2,s);L=torch.where(u,L2,L)
        if n%12==0:w,b=L.argmax(),L.argmin();C[w],s[w],L[w]=C[b],s[b],L[b]
        if n%10==0:log(vol=nom,longue=n,perte=L.min().item())
    b=L.argmin().item();w=bytes(AL[c['al']][k] for k in C[b].tolist());t=texte(c,w);assert len(t)==oct(c)
    f=f'{nom}_{len(t)}.py';open(B+'out/'+f,'wb').write(t);pr=torch.einsum('nj,jk->nk',S[:1000],D[C[b]]).argmax(-1).tolist();cc=compile(t,f,'exec');q=[]
    for i in IS[:1000]:
        e={'X':X[i]/255.};exec(cc,e);q.append(int(e['p']))
    log(vol=nom,gele=f,octets=len(t),tours=n,perte0=L0,perte=L[b].item(),sel=acc(S,D,C[b:b+1],Y[IS]).item(),fichier_vs_gpu=int(np.sum(np.array(q)!=pr)),sha256=hashlib.sha256(t).hexdigest())
if __name__=='__main__':
    POOL=Pool(int(os.environ.get('NP','7')));log(debut=1,numpy=np.__version__,torch=torch.__version__,dev=dev);CA=blocs();TE=oh(Y[IE]);PT=prof()
    g4=['X','sort(X)','G'];bA=[(g4,'L1',13)]*4+[(g4,'CT',12)]*2+[(['X','sort(X)','V'],'L1',13)]*2+[(['X',O[0]],'L1',13)]*2+[(['G','sort(X)'],'L1',13),(['X','G'],'L1',13)]
    b9=['X','sort(X)','sort(X,0)','sort(X)[:,::-1]*X','G','abs(gradient(G))','G*G[::-1]','gradient(G)','cumsum(G,2)'];bB=[(b9,'L1',13)]*3+[(b9,'CT',12)]*2+[(b9+[O[2]],'L1',13)]*2+[(['X','sort(X)','sort(X,0)','sort(X)[:,::-1]*X','G',O[k],'cumsum(G,2)'],'L1',13) for k in range(5)]+[(['X','sort(X)','G',O[2],O[5],O[6]],'L1',13)]*2
    FA=explore('A',[255,240],bA,20,7);FB=explore('B',[1024],bB,42,14,R=4,steps=450,sweeps=0)
    hA=hyp('A',FA[0],PT,range(4 if Q==1 else 2),6,600);hB=hyp('B',FB[0],PT,range(4 if Q==1 else 2),4,500);CA.clear();torch.cuda.empty_cache() if dev=='cuda' else 0
    cand=lambda F,h,t:[(applique(c,h),h) for c in F[:3]]+([(F[0],{})] if any(h.values()) else [])+[(t,{})]   # la meilleure recette est aussi gardee sans changement
    a=finale('A',cand(FA,hA,TA),PT,8,1500 if Q==1 else 60);w=max(a[:-1],key=lambda v:v[0]);longue('A',w[1],w[2],w[3],PT,7);longue('temoinA',TA,a[-1][2],{},PT,7)
    b=finale('B',cand(FB,hB,TB),PT,4,1200 if Q==1 else 60);w=max(b[:-1],key=lambda v:v[0]);longue('B',w[1],w[2],w[3],PT,14);longue('temoinB',TB,b[-1][2],{},PT,1)
    log(fini=1);POOL.terminate()
