import numpy as np,torch,gzip,os,hashlib,json,time
from multiprocessing import Pool
B=os.path.join(os.environ.get('FASHION_DIR','.'),'');dev='cuda'
torch.backends.cuda.matmul.allow_tf32=True
def _load():
    X=np.frombuffer(gzip.open(B+'data/train-images-idx3.gz').read(),np.uint8,offset=16).reshape(-1,28,28)/255.
    y=np.frombuffer(gzip.open(B+'data/train-labels-idx1.gz').read(),np.uint8,offset=8).astype(np.int64)
    P=np.random.default_rng(0).permutation(60000);return X[P],y[P]
X,Y=_load();yt=torch.tensor(Y,device=dev)
PR=[c for c in range(32,127) if c not in(34,92)]
CT=[c for c in range(1,128) if c not in(10,13,34,92)]
NS={};exec('from numpy import*',NS)
def _f(a):
    e,i0,i1=a;c=compile(e,'f','eval');r=[]
    with np.errstate(all='ignore'):
        for i in range(i0,i1):r.append(np.asarray(eval(c,NS,{'X':X[i]}),dtype=np.float32).ravel())
    return np.array(r)
_pool=None
def feats(e,n=60000,off=0):
    global _pool
    if _pool is None:_pool=Pool(7)
    k=500;return np.concatenate(_pool.map(_f,[(e,i,min(i+k,off+n)) for i in range(off,off+n,k)]))
def dic(enc,keys):
    pre,suf=enc
    with np.errstate(all='ignore'):D=np.asarray(eval(f'{pre}c_[{keys}]{suf}',NS),dtype=np.float64)
    if D.shape!=(len(keys),10) or not np.isfinite(D).all() or D.std()==0:return None
    return torch.tensor(D/D.std(),dtype=torch.float32,device=dev)
def ce(S,y,s):   # S (...,n,10), s broadcastable
    Z=S*s;return (torch.logsumexp(Z,-1)-Z.gather(-1,y.expand(Z.shape[:-1]).unsqueeze(-1)).squeeze(-1)).mean(-1)
def scale(S,y,s,it=6):
    s=s.clone()
    for _ in range(it):
        P=torch.softmax(S*s[:,None,None],-1);m=(P*S).sum(-1);v=(P*S*S).sum(-1)-m*m
        g=(m-S.gather(-1,y.expand(S.shape[:-1]).unsqueeze(-1)).squeeze(-1)).mean(-1);st=(g/(v.mean(-1)+1e-9)).clamp(-.5*s,.5*s);s=s-st
    return s
def score(F,D,C):return torch.einsum('nj,rjk->rnk',F,D[C])
def relax(F,y,D,R=8,steps=600,seed=0,lr=.1,t1=.05,bs=2048):
    g=torch.Generator(device=dev).manual_seed(seed);n,N=F.shape;K=len(D)
    th=(torch.randn(R,N,K,device=dev,generator=g)*.3).requires_grad_();ls=torch.full((R,),-1.,device=dev,requires_grad=True)
    op=torch.optim.Adam([th,ls],lr=lr)
    for i in range(steps):
        t=t1**(i/steps);b=torch.randint(n,(bs,),device=dev,generator=g)
        W=torch.softmax(th/t,-1)@D;Z=torch.einsum('nj,rjk->rnk',F[b],W)*ls.exp()[:,None,None]
        l=torch.nn.functional.cross_entropy(Z.reshape(-1,10),y[b].repeat(R))*R
        op.zero_grad();l.backward();op.step()
    return th.argmax(-1).detach(),ls.exp().detach()
@torch.no_grad()
def cd(F,y,D,C,s,sweeps=4,T=4,gen=None,tol=1e-5,tmax=1e9):
    t0=time.time();n,N=F.shape;R=len(C);C=C.clone();r=torch.arange(R,device=dev);Y1=torch.nn.functional.one_hot(y,10).float()
    S=score(F,D,C);s=scale(S,y,s,10);L=ce(S,y,s[:,None,None])
    for sw in range(sweeps):
        L0=L.clone()
        for j in torch.randperm(N,generator=gen).tolist():
            f=F[:,j];P=torch.softmax(S*s[:,None,None],-1);sf=s[:,None]
            G=torch.einsum('n,rnk->rk',f,P-Y1)/n*sf
            A=P*f[None,:,None];H=(torch.diag_embed((A*f[None,:,None]).sum(1))-A.transpose(1,2)@A)/n*(s*s)[:,None,None]
            E=D[None]-D[C[:,j]][:,None]
            q=(E*G[:,None]).sum(-1)+.5*((E@H)*E).sum(-1)
            q[r,C[:,j]]=1e9;top=q.topk(T,largest=False).indices
            best=L.clone();bi=C[:,j].clone()
            for t in range(T):
                k=top[:,t];l=ce(S+f[None,:,None]*(D[k]-D[C[:,j]])[:,None],y,s[:,None,None]);u=l<best
                best=torch.where(u,l,best);bi=torch.where(u,k,bi)
            S+=f[None,:,None]*(D[bi]-D[C[:,j]])[:,None];C[:,j]=bi;L=best
            if time.time()-t0>tmax:break
        S=score(F,D,C);s=scale(S,y,s);L=ce(S,y,s[:,None,None])
        if (L0-L).max()<tol or time.time()-t0>tmax:break
    return C,s,L
@torch.no_grad()
def acc(F,y,D,C):return (score(F,D,C).argmax(-1)==y).float().mean(-1)
def prog(e,enc,keys,c):
    w=bytes(keys[i] for i in c).decode('latin1');return (f'from numpy import*;p=({e}@{enc[0]}c_[[*b"{w}"]]{enc[1]}).argmax()').encode('latin1')
def size(e,enc,N):return len(prog(e,enc,PR,[0]*N))
def T(F):return torch.tensor(F,device=dev)
def log(**k):
    k['t']=time.strftime('%H:%M:%S');s=json.dumps(k,default=float);print(s,flush=True);open(B+'runs/log.jsonl','a').write(s+'\n')
V0E='fft.irfftn(tanh([X*9,*fabs(gradient(X*9))])).T[:8,:6].flat'
V0W='@W@Nlv3)CyQ<<x%y<f^=;ksY-62yV&.YFX/}VR@M[tpg&1?$M.!gspx)q@izQ<a@<3V<80<Wklp+ti2Fq@Aq,FVD/zC9Oi>tL:7K&-=-}|I-%]A/Os;r{R0kl4_d0:8F>NL?)Af[[<P1xV8x'