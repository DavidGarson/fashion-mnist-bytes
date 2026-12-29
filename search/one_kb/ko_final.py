import sys
from ko import *
FU=slice(0,50000)
def full(g):
    F=feats(expr(g));return T(F/F.std())
def finale(DU,k=6,test=False):
    t0=time.time();pop=pickle.load(open(B+'runs2/pop_ko.pkl','rb'));top=sorted(pop,key=lambda v:-v[0])[:k];o=[]
    st=.05 if test else 1
    for m,g,z in top:
        try:
            F=full(g);C,s=relax(F[FU],yt[FU],D,R=5,steps=int(1200*st),seed=555);C,s,L=cd(F[FU],yt[FU],D,C,s,sweeps=1,T=2,tmax=5 if test else 90)
            a=acc(F[50000:55000],yt[50000:55000],D,C).tolist();o.append((float(np.mean(sorted(a)[1:])),g,z));lg(ph=3,sel=o[-1][0],fitH=m,octets=z,L=L.min().item(),e=expr(g));del F
        except Exception as x:lg(ph=3,err=repr(x)[:200],e=expr(g))
        torch.cuda.empty_cache()
    _,g,z=max(o,key=lambda v:v[0]);t=time.time();F=full(g);A=F[FU];y=yt[FU];gen=torch.Generator(device=dev).manual_seed(1024);R=6
    C,s=relax(A,y,D,R=R,steps=int(5000*st),seed=1024,t1=.03);C,s,L=cd(A,y,D,C,s,sweeps=2,T=3,tmax=DU*.3);it=0
    def sv():
        i=L.argmin().item();c=C[i].tolist();p=prog2(expr(g),c);assert len(p)==z<=1024
        open(B+'runs2/'+('repet.py' if test else 'final_ko.py'),'wb').write(p);lg(ph=4,it=it,octets=len(p),L=L[i].item(),sel=acc(F[50000:55000],yt[50000:55000],D,C[i:i+1]).item(),train=acc(A,y,D,C[i:i+1]).item(),s=time.time()-t);return p,C[i:i+1]
    p,c=sv()
    while time.time()-t<DU and not stop():
        it+=1;m=torch.rand(C.shape,device=dev,generator=gen)<(.01 if it%2 else .03);C2=torch.where(m,torch.randint(len(D),C.shape,device=dev,generator=gen),C)
        C2,s2,L2=cd(A,y,D,C2,s,sweeps=1,T=2,tmax=max(1,DU-(time.time()-t)));u=L2<L;C=torch.where(u[:,None],C2,C);s=torch.where(u,s2,s);L=torch.where(u,L2,L)
        if it%8==0:j,w=L.argmin(),L.argmax();C[w]=C[j];s[w]=s[j];L[w]=L[j]
        if it%3==0:sv()
    p,c=sv();co=compile(p,'p','exec');pr=score(F[50000:50500],D,c)[0].argmax(-1).tolist();bad=0
    for i in range(500):
        e={'X':X[50000+i]};exec(co,e);bad+=int(e['p'])!=pr[i]
    lg(fini=time.strftime('%F %T'),desaccords_sur_500=bad)
if __name__=='__main__':finale(float(sys.argv[1])*60,test=len(sys.argv)>2,k=1 if len(sys.argv)>2 else 6)