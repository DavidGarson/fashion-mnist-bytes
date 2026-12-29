"""1 ko, piste B : reseau a une couche cachee dont TOUS les poids viennent d'octets eleves a des puissances."""
from gpu import *
import torch.nn.functional as Fn
def log2(**k):
    k['t']=time.strftime('%H:%M:%S');s=json.dumps(k,default=float);print(s,flush=True);open(B+'runs2/log_mlp.jsonl','a').write(s+'\n')
E0='fft.irfftn(cbrt([X*4,*fabs(gradient(X*4)),sort(X*4)])).T'
def dico(a=12):return dic(('',f'**r_[{a}:{a+10}]'),CT)
def pmlp(e,H,a,nl,c):
    w=''.join(chr(CT[i]) for i in c)
    h={'relu':'maximum(0,{})','abs':'abs({})'}[nl].format(f'W[:,{H}:].reshape({H},-1)@{e}')
    return f'from numpy import*;W=[*b"{w}"]**c_[{a}:{a+10}];p=argmax(W[:,:{H}]@{h})'.encode('latin1')
def cbytes(N,H):assert H%10==0;return H+N*H//10
def weights(W,H,N):return W[...,:H],W[...,H:].reshape(*W.shape[:-2],H,N)
def fwd(F,W,H,N,ls,nl):   # F (b,N) ; W (M,10,B)
    R,A=weights(W,H,N);h=torch.einsum('bn,mhn->mbh',F,A)/N**.5;h=h.relu() if nl=='relu' else h.abs()
    return torch.einsum('mbh,mkh->mbk',h,R)/H**.5*ls.exp()[:,None,None]
def trainm(F,D,H,n,Tt=None,M=4,steps=6000,seed=0,lr=.05,t1=.05,bs=1000,nl='relu',al=.5,tau=2.,init=.3):
    N=F.shape[1];g=torch.Generator(device=dev).manual_seed(seed);K=len(D);Bt=cbytes(N,H)
    th=(torch.randn(M,Bt,K,device=dev,generator=g)*init).requires_grad_();ls=torch.full((M,),-.5,device=dev,requires_grad=True);op=torch.optim.Adam([dict(params=[th],lr=lr),dict(params=[ls],lr=.01)])
    for i in range(steps):
        u=i/steps;t=t1**u;op.param_groups[0]['lr']=lr*(1 if u<.7 else (1-u)/.3+.02);b=torch.randint(n,(bs,),device=dev,generator=g)
        z=fwd(F[b],(torch.softmax(th/t,-1)@D).transpose(1,2),H,N,ls,nl);y=yt[b].repeat(M);l=Fn.cross_entropy(z.reshape(-1,10),y)
        if Tt is not None:l=(1-al)*l+al*tau*Fn.kl_div(Fn.log_softmax(z/tau,-1),Fn.softmax(Tt[b]/tau,-1)[None].expand_as(z),reduction='none').sum(-1).mean()
        op.zero_grad(set_to_none=True);(l*M).backward();op.step()
    return th.detach().argmax(-1),ls.detach()
@torch.no_grad()
def evm(F,D,C,H,ls,a,b,nl='relu'):
    W=D[C].transpose(1,2);return torch.stack([(fwd(F[i:i+2500],W,H,F.shape[1],ls,nl).argmax(-1)==yt[i:i+2500]).float().mean(-1) for i in range(a,b,2500)]).mean(0)