from mlp import *
Tt=torch.load(B+'runs2/prof40.pt')[0]
def trains(F,D,H,n,Tt=None,M=4,steps=6000,seed=0,lr=.05,t0=1.,t1=.05,bs=1000,nl='relu',al=.5,tau=2.,init=.3,ste=0.,ent=0.,gum=0.):
    N=F.shape[1];g=torch.Generator(device=dev).manual_seed(seed);K=len(D);Bt=cbytes(N,H)
    th=(torch.randn(M,Bt,K,device=dev,generator=g)*init).requires_grad_();ls=torch.full((M,),-.5,device=dev,requires_grad=True);op=torch.optim.Adam([dict(params=[th],lr=lr),dict(params=[ls],lr=.01)])
    for i in range(steps):
        u=i/steps;t=t0*(t1/t0)**u;op.param_groups[0]['lr']=lr*(1 if u<.6 else (1-u)/.4+.01);b=torch.randint(n,(bs,),device=dev,generator=g)
        L=th/t
        if gum:L=L-gum*(1-u)*torch.log(-torch.log(torch.rand_like(L).clamp(1e-9,1-1e-7)))
        P=torch.softmax(L,-1);Q=P
        if ste<=u and ste<1:Q=Fn.one_hot(P.argmax(-1),K).float()+P-P.detach()
        z=fwd(F[b],(Q@D).transpose(1,2),H,N,ls,nl);y=yt[b].repeat(M);l=Fn.cross_entropy(z.reshape(-1,10),y)
        if Tt is not None:l=(1-al)*l+al*tau*Fn.kl_div(Fn.log_softmax(z/tau,-1),Fn.softmax(Tt[b]/tau,-1)[None].expand_as(z),reduction='none').sum(-1).mean()
        if ent:l=l+ent*u*-(P*(P+1e-9).log()).sum(-1).mean()
        op.zero_grad(set_to_none=True);(l*M).backward();op.step()
    with torch.no_grad():
        W=(torch.softmax(th/t,-1)@D).transpose(1,2);sa=torch.stack([(fwd(F[i:i+2500],W,H,N,ls,nl).argmax(-1)==yt[i:i+2500]).float().mean(-1) for i in range(40000,50000,2500)]).mean(0)
    return th.detach().argmax(-1),ls.detach(),sa.tolist()
if __name__=='__main__':
    D=dico();F=feats(E0+'[:8,:5].flat');F=T(F/F.std())
    for nm,kw in dict(ste0=dict(ste=0.,t1=.3),ste0_t1=dict(ste=0.,t0=1.,t1=1.),ste4=dict(ste=.4),ent=dict(ent=.3,t1=.02),ste0_lr01=dict(ste=0.,t1=.3,lr=.01),gum=dict(ste=0.,gum=.5,t1=.3)).items():
        t=time.time();C,ls,sa=trains(F,D,40,40000,Tt,M=3,steps=4000,**{'ste':1.,**kw});a=evm(F,D,C,40,ls,40000,50000).tolist();log2(essai=nm,dur=a,flou=sa,s=time.time()-t)