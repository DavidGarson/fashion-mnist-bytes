import re,gzip,hashlib,os,numpy as np
B=os.path.join(os.environ.get('FASHION_DIR','.'),'');os.makedirs(B+'gel',exist_ok=True)
X=np.frombuffer(gzip.open(B+'data/train-images-idx3.gz').read(),np.uint8,offset=16).reshape(-1,28,28)[np.random.default_rng(0).permutation(60000)[50000:]]/255.
def court(src):
    m=re.fullmatch(rb'from numpy import\*;p=\((.*)@c_\[\[\*b"(.*)"\]\]\*\*r_(\[[\d:]+\])\)\.argmax\(\)',src,re.S);assert m
    return b'from numpy import*;p=argmax([*b"'+m[2]+b'"]**c_'+m[3]+b'@'+m[1]+b')'
out=''
for l in(250,300,400):
    s=open(B+f'runs/final_{l}.py','rb').read();t=court(s);a,b=compile(s,'a','exec'),compile(t,'b','exec');d=0
    for x in X:
        e,f={'X':x},{'X':x};exec(a,e);exec(b,f);d+=e['p']!=f['p']
    print(l,len(s),'->',len(t),'differences sur 10000:',d);t=t if d==0 else s
    n=f'fashion{len(t)}.py';open(B+'gel/'+n,'wb').write(t);out+=hashlib.sha256(t).hexdigest()+'  '+n+'\n'
open(B+'gel/SHA256.txt','w').write(out);print(out)