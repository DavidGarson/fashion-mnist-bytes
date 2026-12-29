import sys,random,pickle
from gpu import *
rng=random.Random(11);t00=time.time();DUR=float(sys.argv[1])*60;LIM=1024;SHAPE=14
def lg(**k):
    k['t']=time.strftime('%H:%M:%S');s=json.dumps(k,default=float);print(s,flush=True);open(B+'runs2/log_ko.jsonl','a').write(s+'\n')
stop=lambda:os.path.exists(B+'STOP')
D2=['X','sort(X)','sort(X,0)','cumsum(X,1)','cumsum(X,0)','X*X[:,::-1]','X*X[::-1]','X>0','*[fabs(X-roll(X,i))for i in range(2,%d)]','*[X*roll(X,i*9)for i in range(1,%d)]','*[fabs(X-roll(X,i*28))for i in range(2,%d)]','sort(X-roll(X,1))','sort(X)[:,::-1]*X']
D3=['*fabs(gradient(G))','sort(G)','sort(G,1)','*gradient(G)','G*X','G*roll(G,2)','*fabs(gradient(sort(G)))','*[fabs(G-roll(G,i))for i in range(2,%d)]','G*G[::-1]','*fabs(gradient(G))*X','cumsum(G,2)','G*G[:,:,::-1]']
NL=['cbrt(%s)','sqrt(%s)','%s**.4','tanh(%s*9)','tanh(%s*4)','arctan(%s*9)']
TR=['fft.irfftn(%s)','fft.irfftn(%s)','fft.fftn(%s).real','fft.irfft2(%s)']
def base(g):return g['tr']%(g['nl']%('vstack(['+','.join(['['+','.join(g['a'])+']','G:=fabs(gradient(X))']+g['b'])+'])'))+'.T'
def expr(g):return base(g)+f"[:{g['i']},:{g['j']}].flat"
ENC=('','**r_[12:22]')
def prog2(e,c=(),N=0):
    w=bytes(CT[i] for i in c) if len(c) else b' '*N
    return b'from numpy import*;p=argmax([*b"'+w+b'"]**c_[12:22]@'+e.encode()+b')'
def nch(g):return np.asarray(eval(base(g)+'[:1,:1]',NS,{'X':X[0]})).size
def pick(f,opts):
    s=rng.choice(opts);return s%rng.choice([4,6,8,12]) if '%d' in s else s
def mut(g):
    g={**g,'a':list(g['a']),'b':list(g['b'])}
    for _ in range(rng.choice([1,1,2,3])):
        k=rng.choice(['a','a','b','b','b','nl','tr','ij','ij'])
        if k in'ab' and len(k)==1:
            O=D2 if k=='a' else D3;l=g[k];m=rng.choice('aar d'.replace(' ',''))
            if m=='a':
                x=pick(0,O)
                if x not in l:l.append(x)
            elif m=='d' and len(l)>(k=='a'):l.pop(rng.randrange(len(l)))
            elif l:l[rng.randrange(len(l))]=pick(0,O)
        elif k=='nl':g['nl']=rng.choice(NL)
        elif k=='tr':g['tr']=rng.choice(TR)
        else:g['asp']=rng.choice([.6,.8,1,1.25,1.6,2])
    return g
def fill(g):
    n=nch(g);o=[]
    for i in range(3,15):
        for j in range(3,15):
            z=len(prog2(expr({**g,'i':i,'j':j}),N=n*i*j))
            if LIM-45<z<=LIM:o.append((abs(np.log(i/j/g['asp']))-(z-LIM)/150,z,i,j))
    if not o:return None
    _,z,i,j=min(o);return {**g,'i':i,'j':j,'n':n},z
CA={}
def F30(g):
    e=base(g)
    if e not in CA:
        F=np.concatenate([feats(e+'[:14,:14].flat',20000),feats(e+'[:14,:14].flat',10000,40000)])
        if not np.isfinite(F).all():return None
        if len(CA)>2:CA.pop(next(iter(CA)))
        CA[e]=F.reshape(30000,14,14,-1)
    F=CA[e][:,:g['i'],:g['j']].reshape(30000,-1);return T(np.ascontiguousarray(F/F.std()))
D=dic(ENC,CT)
def quick(F,seed):
    A=F[:20000];C,s=relax(A,yt[:20000],D,R=5,steps=500,seed=seed);C,s,L=cd(A,yt[:20000],D,C,s,sweeps=1,T=2);a=acc(F[20000:],yt[40000:50000],D,C).tolist();return float(np.mean(sorted(a)[1:])),max(a)
g0=dict(a=['X','sort(X)','sort(X,0)'],b=['*fabs(gradient(G))'],nl='cbrt(%s)',tr='fft.irfftn(%s)',asp=1)
Q=[g0,{**g0,'asp':1.6},{**g0,'nl':'sqrt(%s)'},{**g0,'nl':'%s**.4'},{**g0,'a':['X','sort(X)']},{**g0,'b':['*fabs(gradient(G))','sort(G)']},{**g0,'a':['X','sort(X)','sort(X,0)','*[fabs(X-roll(X,i))for i in range(2,8)]']},{**g0,'b':['*[fabs(G-roll(G,i))for i in range(2,6)]']},{**g0,'b':['*fabs(gradient(G))','*[fabs(G-roll(G,i))for i in range(2,4)]']}]
if __name__=='__main__':
    lg(debut=time.strftime('%F %T'));pop=[];seen=set();n=0
    while time.time()-t00<DUR and not stop():
        g=Q.pop(0) if Q else mut(rng.choice(sorted(pop,key=lambda v:-v[0])[:7])[1])
        try:
            r=fill(g)
            if r is None:continue
            g,z=r;e=expr(g)
            if e in seen:continue
            seen.add(e);t=time.time();F=F30(g)
            if F is None:lg(err='nan',e=e);continue
            m,mx=quick(F,n);n+=1
        except Exception as x:lg(err=repr(x)[:120],g=str(g)[:200]);torch.cuda.empty_cache();continue
        pop.append((m,g,z));lg(n=n,fit=m,max=mx,octets=z,N=F.shape[1],e=e,s=time.time()-t);pickle.dump(pop,open(B+'runs2/pop_ko.pkl','wb'));del F
    lg(fin_evolution=time.strftime('%F %T'),n=n)