"""Mesure finale. Ecrit avant la campagne. python mesure.py conf|test fichier.py ...
Execute chaque fichier tel quel, image par image. N'importe ni torch ni le code de recherche."""
import sys,os,gzip,hashlib,json,time
from math import comb,sqrt
import numpy as np
B=os.path.dirname(os.path.abspath(__file__))+'/';mode=sys.argv[1]
r=lambda p,o:np.frombuffer(gzip.open(B+'data/'+p+'.gz').read(),np.uint8,offset=o)
if mode=='test':
    X,y=r('t10k-images-idx3',16),r('t10k-labels-idx1',8);X=X.reshape(-1,28,28)/255.
    if os.path.exists(B+'runs/TEST_FAIT') and '--verif' not in sys.argv:sys.exit('TEST deja utilise (protocole)')
else:
    X,y=r('train-images-idx3',16),r('train-labels-idx1',8);P=np.random.default_rng(0).permutation(60000)[55000:];X=X.reshape(-1,28,28)[P]/255.;y=y[P]
def run(f):
    s=open(f,'rb').read();c=compile(s,f,'exec');o=[]
    for x in X:
        e={'X':x.copy()};exec(c,e);o.append(int(e['p']))
    return s,np.array(o)==y
def wil(k,n,z=1.96):
    p=k/n;d=1+z*z/n;m=p+z*z/2/n;h=z*sqrt(p*(1-p)/n+z*z/4/n/n);return round((m-h)/d,4),round((m+h)/d,4)
_,v0=run(B+'v0_256.py');print('v0',v0.mean())
for f in [a for a in sys.argv[2:] if a[0]!='-']:
    s,ok=run(f);b=int((ok&~v0).sum());c=int((~ok&v0).sum());n=b+c
    pv=min(1,2*sum(comb(n,i) for i in range(min(b,c)+1))/2**n)
    print(json.dumps(dict(mode=mode,f=os.path.basename(f),octets=len(s),sha256=hashlib.sha256(s).hexdigest(),bonnes=int(ok.sum()),n=len(ok),acc=float(ok.mean()),wilson=wil(int(ok.sum()),len(ok)),gagnees=b,perdues=c,p_mcnemar=pv,numpy=np.__version__)))
if mode=='test':open(B+'runs/TEST_FAIT','a').write(time.strftime('%F %T')+' '+' '.join(sys.argv[2:])+'\n')