"""Usage: python verify.py DATA_DIR program.py [more.py]   (X: 28x28 float in [0,1], p: class)"""
import sys,gzip,glob,os,hashlib
import numpy as np
d=sys.argv[1];r=lambda p,o:np.frombuffer(gzip.open(glob.glob(os.path.join(d,p))[0]).read(),np.uint8,offset=o)
X=r('t10k-images-idx3*',16).reshape(-1,28,28)/255.;y=r('t10k-labels-idx1*',8)
for f in sys.argv[2:]:
    s=open(f,'rb').read();c=compile(s,f,'exec');k=0
    for x,t in zip(X,y):
        e={'X':x.copy()};exec(c,e);k+=int(e['p']==t)
    print(f'{f}: {len(s)} bytes, {k}/{len(y)} = {k/len(y):.2%}, numpy {np.__version__}, sha256 {hashlib.sha256(s).hexdigest()}')