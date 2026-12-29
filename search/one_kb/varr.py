from gpu import *
import torch.nn.functional as Fn
def log2(**k):
    k['t']=time.strftime('%H:%M:%S');s=json.dumps(k,default=float);print(s,flush=True);open(B+'runs2/log_var.jsonl','a').write(s+'\n')
ID=np.r_[0:20000,40000:50000]
def get(e):
    F=np.concatenate([feats(e,20000),feats(e,10000,40000)]);return T(F/F.std())
def libre(F,steps=4000):
    m,sd=F.mean(0),F.std(0)+1e-6;Z=(F-m)/sd;W=torch.zeros(F.shape[1],10,device=dev,requires_grad=True);op=torch.optim.Adam([W],lr=.003);sc=torch.optim.lr_scheduler.CosineAnnealingLR(op,steps);y=yt[:20000]
    for i in range(steps):
        b=torch.randint(20000,(1000,),device=dev);l=Fn.cross_entropy(Z[b]@W,y[b])+3e-4*W.pow(2).sum();op.zero_grad();l.backward();op.step();sc.step()
    return ((Z[20000:]@W).argmax(1)==yt[40000:50000]).float().mean().item()
def octets(F,R=4,steps=600):
    D=dic(('','**r_[12:22]'),CT);C,s=relax(F[:20000],yt[:20000],D,R=R,steps=steps);C,s,L=cd(F[:20000],yt[:20000],D,C,s,sweeps=2,T=3,tmax=40);return acc(F[20000:],yt[40000:50000],D,C).tolist()
b0='X*4,*fabs(gradient(X*4)),sort(X*4)'
E={'temoin 784':f'fft.irfftn(cbrt([{b0}])).T[:14,:14].flat',
'roll 32x5x5':'fft.irfftn(cbrt([X-0,*[fabs(X-roll(X,i))for i in range(1,32)]])).T[:5,:5].flat',
'roll pas 9':'fft.irfftn(cbrt([X-0,*[fabs(X-roll(X,i*9))for i in range(1,32)]])).T[:5,:5].flat',
'roll signe relu':'fft.irfftn(cbrt([X,*[maximum(0,X-roll(X,i*9))for i in range(-15,16)]])).T[:5,:5].flat',
'produits':'fft.irfftn(cbrt([X*roll(X,i*9)for i in range(32)])).T[:5,:5].flat',
'niveaux':'fft.irfftn([*[X>i/8 for i in range(8)],*[fabs(g)>i/20 for g in gradient(X)for i in range(1,5)]]).T[:7,:7].flat',
'gg':'fft.irfftn(cbrt([X,*(G:=fabs(gradient(X))),*fabs(gradient(G)).reshape(-1,28,28),sort(X),sort(X,0)])).T[:9,:9].flat',
'sort sur roll':'fft.irfftn(cbrt([X,*[fabs(X-roll(X,i*9))for i in range(1,12)],sort(X),*[sort(fabs(X-roll(X,i*9)))for i in range(1,4)]])).T[:7,:7].flat',
'2 etages':'fft.irfftn(cbrt([x-0 for g in[X,*fabs(gradient(X))]for x in[g,sort(g),*fabs(gradient(g))]])).T[:8,:8].flat'}
for n,e in E.items():
    try:
        t=time.time();F=get(e);a=libre(F);t1=time.time();o=octets(F);log2(n=n,N=F.shape[1],code=len(prog(e,('','**r_[12:22]'),PR,[]))-7,libre=a,octets=o,s=time.time()-t)
    except Exception as x:log2(n=n,err=repr(x)[:200]);torch.cuda.empty_cache()