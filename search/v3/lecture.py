"""Lit un role (CONF3 ou TEST) avec les fichiers reels, tels quels. Usage: conf3.py conf|test fichier.py ..."""
import numpy as np,gzip,sys,hashlib,json,os
from math import comb,sqrt
D='data/';r=lambda f,o:np.frombuffer(gzip.open(D+f).read(),np.uint8,offset=o)
if sys.argv[1]=='conf':
    P=np.random.default_rng(0).permutation(60000)[35000:40000];X=r('train-images-idx3.gz',16).reshape(-1,28,28)[P];y=r('train-labels-idx1.gz',8)[P]
else:X=r('t10k-images-idx3.gz',16).reshape(-1,28,28);y=r('t10k-labels-idx1.gz',8)
ok={}
for f in sys.argv[2:]:
    s=open(f,'rb').read();c=compile(s,f,'exec');p=[]
    for x in X:
        e={'X':x/255.};exec(c,e);p.append(int(e['p']))
    p=np.array(p);n=len(y);k=int((p==y).sum());a=k/n;z=1.96;m=(a+z*z/2/n)/(1+z*z/n);h=z*sqrt(a*(1-a)/n+z*z/4/n/n)/(1+z*z/n);ok[f]=p==y
    print(json.dumps(dict(role=sys.argv[1],f=os.path.basename(f),octets=len(s),bonnes=k,n=n,acc=a,ic=[round(m-h,4),round(m+h,4)],numpy=np.__version__,pred=hashlib.sha256(p.astype(np.uint8).tobytes()).hexdigest()[:12],sha256=hashlib.sha256(s).hexdigest())))
F=list(ok)
for i in range(0,len(F)-1,2):   # paires (nouveau, reference)
    g=int((ok[F[i]]&~ok[F[i+1]]).sum());q=int((~ok[F[i]]&ok[F[i+1]]).sum());t=g+q;pv=min(1,2*sum(comb(t,j) for j in range(min(g,q)+1))/2**t);d=(g-q)/len(y);se=sqrt(t-(g-q)**2/len(y))/len(y)
    print(json.dumps(dict(role=sys.argv[1],nouveau=os.path.basename(F[i]),reference=os.path.basename(F[i+1]),gagnees=g,perdues=q,ecart=d,ic=[round(d-1.96*se,4),round(d+1.96*se,4)],p_mcnemar=pv)))
