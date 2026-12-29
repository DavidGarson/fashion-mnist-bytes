"""1 ko : petit reseau convolutif a poids ternaires. Modele torch = programme numpy, a l'octet pres."""
import numpy as np,torch,os,gzip,time,json,itertools
import torch.nn.functional as F
B=os.path.join(os.environ.get('FASHION_DIR','.'),'');dev='cuda';os.makedirs(B+'runs2',exist_ok=True)
torch.backends.cudnn.benchmark=True
def load():
    X=np.frombuffer(gzip.open(B+'data/train-images-idx3.gz').read(),np.uint8,offset=16).reshape(-1,28,28);y=np.frombuffer(gzip.open(B+'data/train-labels-idx1.gz').read(),np.uint8,offset=8).astype(np.int64)
    P=np.random.default_rng(0).permutation(60000);return X[P],y[P]
XN,YN=load();X=torch.tensor(XN,device=dev).float()/255;Y=torch.tensor(YN,device=dev)
def log(f='log2.jsonl',**k):
    k['t']=time.strftime('%H:%M:%S');s=json.dumps(k,default=float);print(s,flush=True);open(B+'runs2/'+f,'a').write(s+'\n')
def grad(x):   # np.gradient
    a=torch.empty_like(x);a[:,1:-1]=(x[:,2:]-x[:,:-2])/2;a[:,0]=x[:,1]-x[:,0];a[:,-1]=x[:,-1]-x[:,-2]
    b=torch.empty_like(x);b[...,1:-1]=(x[...,2:]-x[...,:-2])/2;b[...,0]=x[...,1]-x[...,0];b[...,-1]=x[...,-1]-x[...,-2];return a,b
INP={'X':lambda x:[x],
'X,*gradient(X*3)':lambda x:[x,*grad(x*3)],
'X,*fabs(gradient(X*3))':lambda x:[x,*[g.abs() for g in grad(x*3)]],
'X,*gradient(X*3),X**0':lambda x:[x,*grad(x*3),torch.ones_like(x)],
'X,*fabs(gradient(X*3)),sort(X)':lambda x:[x,*[g.abs() for g in grad(x*3)],x.sort(-1).values],
'X,*gradient(X*3),sort(X)':lambda x:[x,*grad(x*3),x.sort(-1).values],
'X,X**0':lambda x:[x,torch.ones_like(x)]}
def geom(c):
    h=28
    for s in c['st']:h=(h+s-1)//s
    K=c['C']*(c['k']**2 if c['k'] else 1);return h,K,len(c['st'])*c['C']*K,10*c['C']*h*h
NQ={3:5,5:3,2:7}   # poids par octet
def code(c,w='',esc=False):
    C,k,q,st=c['C'],c['k'],c['q'],c['st'];h,K,n1,n2=geom(c);L=len(st)
    sh=f'vstack([roll(x,divmod(j,{k}),(1,2))for j in range({k*k})])' if k else 'array([roll(v,divmod(j%9,3),(0,1))for j,v in enumerate(x)])'
    e=f'tensordot(w,{sh},1)';e=f'maximum(0,{e})' if c['nl']=='relu' else f'abs({e})'
    if len(set(st))==1:loop=f'for w in W[:{n1}].reshape({L},{C},-1):x={e}[:,::{st[0]},::{st[0]}]'
    else:loop=f'for w,s in zip(W[:{n1}].reshape({L},{C},-1),({",".join(map(str,st))})):x={e}[:,::s,::s]'
    if c['cen']=='g':loop+=';x-=x.mean()'
    if c['cen']=='c':loop+=';x-=x.mean((1,2))[:,None,None]'
    m={3:'%3-1',5:'%5-2',2:'%2*2-1'}[q]
    return f'#coding:l1\nfrom numpy import*;W=(c_[[*map(ord,"{w}")]]//{q}**r_[:{NQ[q]}]{m}).flat;x=resize([{c["inp"]}],({C},28,28))\n{loop}\np=argmax(W[-{n2}:].reshape(10,-1)@x.flat)'
def taille(c):
    h,K,n1,n2=geom(c);return len(code(c))+-(-(n1+n2)//NQ[c['q']]),n1+n2
class Net(torch.nn.Module):
    def __init__(s,c,M,seed=0):
        super().__init__();s.c,s.M=c,M;h,K,n1,n2=geom(c);g=torch.Generator().manual_seed(seed);s.h=h
        a=1.0 if c['q']==3 else 1.4
        s.W=torch.nn.ParameterList([torch.nn.Parameter(torch.randn(M,c['C'],K,generator=g)*a*.8) for _ in c['st']]);s.R=torch.nn.Parameter(torch.randn(M,10,c['C']*h*h,generator=g)*a*.6)
        s.ls=torch.nn.Parameter(torch.zeros(M));C=c['C']
        if not c['k']:
            D=torch.zeros(C,1,3,3)
            for j in range(C):a_,b_=divmod(j%9,3);D[j,0,2-a_,2-b_]=1
            s.register_buffer('D',D.repeat(M,1,1,1))
    def q(s,w):
        q=s.c['q']
        if q==2:t=torch.where(w>=0,1.,-1.);cl=w.clamp(-1.5,1.5)
        else:m=(q-1)//2;t=w.round().clamp(-m,m);cl=w.clamp(-m-.5,m+.5)
        return cl+(t-cl).detach()
    def forward(s,x,off=0):
        c,M=s.c,s.M;C,k=c['C'],c['k'];f=torch.stack(INP[c['inp']](x),1);f=f[:,torch.arange(C,device=x.device)%f.shape[1]];x=f.repeat(1,M,1,1)
        for w,st in zip(s.W,c['st']):
            w=s.q(w)
            if k:
                x=F.pad(x,(k-1,0,k-1,0),mode='circular');v=w.view(M*C,k,k,C).permute(0,3,1,2).flip(2,3);x=F.conv2d(x,v,stride=st,groups=M)
            else:x=F.conv2d(F.pad(x,(2,0,2,0),mode='circular'),s.D,groups=M*C,stride=st);x=F.conv2d(x,w.reshape(M*C,C,1,1),groups=M)
            x=x.abs() if c['nl']=='abs' else F.relu(x);h=x.shape[-1];x=x.reshape(-1,M,C,h,h)
            if c['cen']=='g':x=x-x.mean((2,3,4),keepdim=True)
            if c['cen']=='c':x=x-x.mean((3,4),keepdim=True)
            x=x/(x.pow(2).mean((2,3,4),keepdim=True).sqrt()+1e-6);x=x.reshape(-1,M*C,h,h)
        z=torch.einsum('bmi,mki->bmk',x.reshape(-1,M,C*s.h**2),s.q(s.R));return z*(s.ls.exp()/(C*s.h**2)**.5)[:,None]
    def flat(s,m):
        with torch.no_grad():return np.concatenate([s.q(w)[m].cpu().numpy().ravel() for w in s.W]+[s.q(s.R)[m].cpu().numpy().ravel()]).round().astype(int)
def aug(x,g):
    n=len(x);fl=torch.rand(n,device=dev,generator=g)<.5;x=torch.where(fl[:,None,None],x.flip(-1),x);a=torch.randint(-1,2,(2,),device='cpu').tolist()
    return torch.roll(x,a,(1,2)),fl
def train(c,M=4,ep=20,n=40000,T=None,seed=0,lr=.02,bs=500,al=.7,tau=2.,net=None,ag=True):
    net=net or Net(c,M,seed).to(dev);op=torch.optim.Adam([dict(params=[*net.W,net.R],lr=lr),dict(params=[net.ls],lr=.01)],betas=(.9,.99));g=torch.Generator(device=dev).manual_seed(seed);torch.manual_seed(seed);N=ep*(n//bs);i=0
    for e in range(ep):
        for b in torch.randperm(n,device=dev,generator=g).split(bs):
            u=i/N;op.param_groups[0]['lr']=lr*min(1,i/100)*(.5+.5*np.cos(np.pi*u))+1e-5;x=X[b];y=Y[b];fl=None
            if ag:x,fl=aug(x,g)
            z=net(x);l=F.cross_entropy(z.reshape(-1,10),y.repeat_interleave(net.M))
            if T is not None:
                t=T[0][b] if fl is None else torch.where(fl[:,None],T[1][b],T[0][b]);l=(1-al)*l+al*tau*F.kl_div(F.log_softmax(z/tau,-1),F.softmax(t/tau,-1)[:,None].expand_as(z),reduction='none').sum(-1).mean()*tau
            op.zero_grad(set_to_none=True);(l*net.M).backward();op.step();i+=1
    return net
@torch.no_grad()
def ev(net,a,b):return sum((net(X[i:min(i+1000,b)]).argmax(-1)==Y[i:min(i+1000,b),None]).float().sum(0) for i in range(a,b,1000)).div(b-a)
def emit(c,w):
    q=c['q'];p=NQ[q];off={3:1,5:2,2:0}[q];d=(w+off) if q!=2 else (w+1)//2;h,K,n1,n2=geom(c);pad=-(n1+n2)%p;d=np.r_[d[:n1],np.zeros(pad,int),d[n1:]].reshape(-1,p);v=(d*q**np.arange(p)).sum(1);o=''
    for a in v:
        a=int(a);Q=q**p
        if a in(0,10) and a+Q<256:a+=Q
        o+={0:'\\0',10:'\\n',13:'\\r',34:'\\"',92:'\\\\'}.get(a,chr(a))
    return code(c,o).encode('latin1')
def teacher(n,name,ep=16):
    f=B+f'runs2/{name}.pt'
    if os.path.exists(f):return torch.load(f)
    nn=torch.nn;bl=lambda a,b,s=1:nn.Sequential(nn.Conv2d(a,b,3,s,1,bias=False),nn.BatchNorm2d(b),nn.ReLU(True))
    net=nn.Sequential(bl(1,32),bl(32,48,2),bl(48,96),nn.Dropout(.15),bl(96,128,2),bl(128,192),nn.AdaptiveAvgPool2d(2),nn.Flatten(),nn.Dropout(.4),nn.Linear(768,10)).to(dev)
    op=torch.optim.SGD(net.parameters(),lr=.1,momentum=.9,weight_decay=5e-4,nesterov=True);sc=torch.optim.lr_scheduler.OneCycleLR(op,.2,total_steps=ep*-(-n//250));g=torch.Generator(device=dev).manual_seed(7)
    for e in range(ep):
        net.train()
        for b in torch.randperm(n,device=dev,generator=g).split(250):
            x,_=aug(X[b],g)
            l=F.cross_entropy(net(x[:,None]),Y[b],label_smoothing=.05)
            op.zero_grad();l.backward();op.step();sc.step()
        if e in(0,1,5):log(prof=name,ep=e,l=l.item())
    net.eval()
    with torch.no_grad():T=[torch.cat([net((X[i:i+500].flip(-1) if fl else X[i:i+500])[:,None]) for i in range(0,60000,500)]) for fl in(0,1)]
    a,b=(40000,50000) if n==40000 else (50000,55000);log(prof=name,acc=(T[0][a:b].argmax(1)==Y[a:b]).float().mean().item());torch.save(T,f);return T