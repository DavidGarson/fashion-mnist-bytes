import random,sys,traceback
from kb import *
rng=random.Random(5);t0=time.time();DUR=float(sys.argv[1])*60;stop=lambda:os.path.exists(B+'STOP')
log(debut=time.strftime('%F %T'));T=teacher(40000,'prof40')
STS=[(2,2),(2,2,2),(2,1,2),(1,2,2),(2,1,2,2),(2,2,1,2),(2,1,2,1,2),(2,2,2,1),(4,2),(2,2,2,2),(1,2,2,2),(2,2,1),(3,2),(2,1,1,2,2)]
LIM=1008
def fit(c):
    best=None
    for C in range(3,49):
        d={**c,'C':C};z,n=taille(d)
        if z<=LIM and d['k']>=0:best=(d,z,n)
    return best
def rnd():return dict(k=rng.choice([0,2,3]),st=rng.choice(STS),nl=rng.choice(['relu','relu','abs']),cen=rng.choice(['','g','c']),inp=rng.choice(list(INP)),q=rng.choice([3,3,3,5,2]))
def mut(c):
    c={k:v for k,v in c.items() if k!='C'};r=rnd()
    for k in rng.sample(list(r),rng.choice([1,1,2])):c[k]=r[k]
    return c
base=dict(k=3,st=(2,2,2),nl='relu',cen='g',inp='X,*gradient(X*3)',q=3)
Q=[base,{**base,'k':2},{**base,'k':0},{**base,'k':2,'st':(2,1,2,2)},{**base,'k':0,'st':(2,1,2,2)},{**base,'cen':''},{**base,'cen':'c'},{**base,'nl':'abs'},{**base,'inp':'X,*fabs(gradient(X*3)),sort(X)'},{**base,'q':5},{**base,'q':2}]
pop=[];seen=set();n=0
# reglages d'entrainement sur la base
d,z,nw=fit(base)
for nm,kw in(('defaut',{}),('sans aug',dict(ag=False)),('sans prof',dict(T=None)),('lr .01',dict(lr=.01)),('lr .05',dict(lr=.05))):
    a=ev(train(d,M=3,ep=12,seed=9,**{'T':T,**kw}),40000,50000).tolist();log(reglage=nm,fit=float(np.mean(a)),accs=a)
AG=None
while time.time()-t0<DUR and not stop():
    c=Q.pop(0) if Q else (rnd() if rng.random()<.2 else mut(rng.choice(sorted(pop,key=lambda v:-v[0])[:8])[1]))
    f=fit(c)
    if f is None:continue
    d,z,nw=f;key=str(sorted(d.items()))
    if key in seen:continue
    seen.add(key)
    try:
        t=time.time();a=ev(train(d,M=3,ep=12,T=T,seed=n,ag=False),40000,50000).tolist();n+=1;m=float(np.mean(a));pop.append((m,d));log(n=n,fit=m,max=max(a),octets=z,poids=nw,c=d,s=time.time()-t)
    except Exception as x:log(err=repr(x)[:200],c=d);torch.cuda.empty_cache()
log(fini=time.strftime('%F %T'),n=n)