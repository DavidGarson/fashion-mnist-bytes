from mlp import *
Tt=torch.load(B+'runs2/prof40.pt')[0];D=dico();G=feats(E0+'[:14,:14].flat').reshape(60000,14,14,4);print('var ok',flush=True)
def sl(i,j):
    F=G[:,:i,:j].reshape(60000,-1);return T(np.ascontiguousarray(F/F.std()))
first=1
for (i,j),H,kw in [((8,5),40,{}),((8,5),40,dict(Tt=None)),((9,7),30,{}),((11,9),20,{}),((8,5),40,dict(nl='abs')),((8,5),40,dict(lr=.1)),((6,5),60,{})]:
    F=sl(i,j);N=F.shape[1];t=time.time();C,ls=trainm(F,D,H,40000,**{'Tt':Tt,**kw});nl=kw.get('nl','relu');e=E0+f'[:{i},:{j}].flat';p=pmlp(e,H,12,nl,C[0].tolist())
    log2(N=N,H=H,kw=[k for k in kw],octets=len(p),accH=evm(F,D,C,H,ls,40000,50000,nl).tolist(),train=evm(F,D,C,H,ls,0,20000,nl).max().item(),s=time.time()-t)
    if first:
        first=0;co=compile(p,'p','exec');W=D[C[:1]].transpose(1,2);pr=fwd(F[50000:50300],W,H,N,ls[:1],nl)[0].argmax(-1).tolist();bad=0
        for k in range(300):
            ee={'X':X[50000+k]};exec(co,ee);bad+=int(ee['p'])!=pr[k]
        print('desaccords',bad,flush=True)