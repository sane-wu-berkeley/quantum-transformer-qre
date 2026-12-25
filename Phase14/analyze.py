"""CPU analysis. Only NumPy is needed. Run inside Phase14."""
import csv, gzip, math
from pathlib import Path
from itertools import product
from decimal import Decimal as D, getcontext
import numpy as np
getcontext().prec=72
R=Path(__file__).resolve().parent/'results'
R.mkdir(exist_ok=True)
def save(name,rows):
    with (R/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def matrix_checks():
    out=[]
    for h,s in product((1,2,3),(1,2,3)):
        a=np.array([b for b in product(range(s+1),repeat=h) if sum(b)<=s])
        X=a/s
        U=np.prod(X[:,None,:]**a[None,:,:],axis=-1)
        U/=np.sqrt([math.prod(math.factorial(int(j)) for j in b) for b in a])
        size=len(X)
        assert size==math.comb(h+s,s)
        bound=np.linalg.svd(U,compute_uv=False)[-1]**2
        # Basis for the zero-sum subspace of coefficients.
        Z=np.linalg.qr(np.eye(size)[:,1:]-np.eye(size)[:,0:1])[0]
        assert np.max(abs(Z.sum(0)))<1e-12
        for n in [47,83,139]:
            E=np.exp(np.einsum('ij,kj->ik',X,X)/n)
            A=np.exp(-np.square(X[:,None]-X[None,:]).sum(-1)/(2*n))
            scale=np.exp(np.square(X).sum(-1)/(2*n))
            assert np.max(abs(A*scale[:,None]*scale[None]-E))<1e-14
            r=n//size
            T=r*E/(r*E.sum(1,keepdims=True)+n-r*size)
            smallest=np.linalg.eigvalsh(E)[0]*n**s
            response=np.linalg.svd(np.einsum('ij,jk->ik',T,Z),compute_uv=False)[-1]*n**s
            assert smallest>bound*.999 and response>bound*r/(n*np.exp(1/n))*.999
            out.append(dict(h=h,s=s,n=n,nodes=size,gram_bound=bound,scaled_eigen=smallest,scaled_response=response))
    save('matrix',out)

def witness():
    rng=np.random.default_rng(1403)
    out=[]; noise=[]; rounded=[]
    # Each tuple lists the four tokens repeated in equal blocks.
    cases={'even':([-1,0,0,1],[1,-1,-1,1]),'skew':([-1,0,.5,.5],[.25,-.75,.25,.25]),
           'control':([-1,0,0,1],[-1,0,0,1])}
    for j in range(4,15):
        n=2**j
        for label,(k,v) in cases.items():
            a=[(D(x)/n).exp() for x in k]
            target=D(n)**2*sum(x*D(y) for x,y in zip(a,v))/sum(a)
            if label=='even':
                t=(D(1)/n).exp()
                assert abs(target-n*n*((t-1)/(t+1))**2)<D('1e-58')
            y=float(target)
            idx=np.array([rng.permutation(n)%4 for _ in range(64)])
            K=np.array(k)[idx]; V=np.array(v)[idx]
            assert (V.sum(1)==0).all()
            m1=(K*V).mean(1);m2=(K*K*V).mean(1)
            if label!='control':assert np.all(m1==0)
            z=K/n
            L=n*m1/(1+z.mean(1))
            Q=(n*m1+m2/2)/(1+z.mean(1)+(z*z).mean(1)/2)
            E=n*n*(np.expm1(z)*V).mean(1)/(1+np.expm1(z).mean(1))
            assert np.allclose(E,y,atol=1e-11,rtol=1e-12)
            def acc(x):
                return ((x>=0).mean()+(-x<0).mean())/2
            assert acc(Q)==1 and acc(L)==(1 if label=='control' else .5)
            assert max(abs(y-Q))<=math.exp(2/n)/(3*n)
            out.append(dict(case=label,n=n,paired_permutations=64,exact=y,linear=L[0],quad=Q[0],
                        mae_linear=abs(y-L[0]),mae_quad=abs(y-Q[0]),exact_acc=acc(E),linear_acc=acc(L),quad_acc=acc(Q)))
            if label!='even':continue
            for fmt in (np.float16,np.float32,np.float64):
                # Only storage of the unnormalized weights or moments is reduced.
                w=np.exp(np.array(k)/n).astype(fmt).astype(float)
                direct=n*n*(w@v)/sum(w)
                stable=n*n*(w-1)@v/sum(w)
                assert abs(stable-direct)<1e-6
                M1,M2=np.array([m1[0],m2[0]]).astype(fmt).astype(float)
                pred=(n*M1+.5*M2)/(1+.25/n**2)
                rounded.append(dict(n=n,precision=fmt.__name__,weight_output=direct,moment_output=pred,
                                    weight_abs=abs(y-direct),moment_abs=abs(y-pred)))
            for sigma in (1e-8,1e-6,1e-4,.1/n**2):
                samples=20000
                signal=y+sigma*n*n*rng.standard_normal(samples)
                prob=.5*math.erfc(-y/(math.sqrt(2)*n*n*sigma))
                assert abs((signal>0).mean()-prob)<.02
                noise.append(dict(n=n,rule='scaled' if sigma==.1/n**2 else 'fixed',sigma=sigma,
                                  trials=samples,empirical=(signal>0).mean(),predicted=prob))
    save('witness',out);save('weight_precision',rounded);save('noise',noise)

def cut():
    # Prefix moments are encoded once. The decoder sees all keys and the suffix.
    rng=np.random.default_rng(1404)
    values=rng.uniform(-1,1,(4096,3))
    keys=np.array([-1.,0.,1.])
    out=[]
    for j in [6,8,10,12,14]:
        n=2**j
        for H in (0,1,math.isqrt(n),n//2):
            N=n-H
            rho=N/n;b=H/n
            f=np.array([N//3,N-2*(N//3),N//3])/N
            mean=(values*f).sum(1)
            c1=((values-mean[:,None])*(keys*f)).sum(1)
            c2=((values-mean[:,None])*(keys**2*f)).sum(1)
            def quant(x,bits):
                return np.rint(x*(2**(bits-2)))/(2**(bits-2))
            for mode in ('exact_moments','drop_mean','fixed8','adaptive','adaptive_no_mean','adaptive_fixed_mean'):
                bits=8+j if mode.startswith('adaptive') else 8
                mb=0 if not H or mode in ('drop_mean','adaptive_no_mean') else 8+(math.ceil(math.log2(H)) if mode=='adaptive' else 0)
                M=quant(mean,mb) if mb else np.zeros_like(mean)
                A=quant(c1,bits);B=quant(c2,8)
                if mode=='exact_moments':M,A,B=mean,c1,c2
                errs=[]
                for suffix in (-1.,1.):
                    for q in (-1.,.5,1.):
                        w=np.expm1(keys*q/n); t=np.expm1(suffix*q/n)
                        ref=n*n*rho*(((values-rho*mean[:,None])*(w*f)).sum(1)-b*t*mean)/(1+rho*(w@f)+b*t)
                        a1=keys@f; a2=keys**2@f
                        raw=rho*(A+b*(a1-suffix)*M)
                        second=rho*(B+b*(a2-suffix**2)*M)
                        denom=1+q*(rho*a1+b*suffix)/n+q*q*(rho*a2+b*suffix**2)/(2*n*n)
                        est=(n*q*raw+q*q*second/2)/denom
                        errs.append(abs(est-ref))
                        if mode=='exact_moments':
                            assert np.max(errs[-1])<=math.exp(2/n)/(3*n)
                e=np.max(errs,axis=0)
                out.append(dict(n=n,H=H,method=mode,nominal_bits=bits+8+mb if mode!='exact_moments' else '',
                            inputs=len(e),median=np.median(e),p95=np.quantile(e,.95),maximum=e.max()))
    save('cut',out)

def heads():
    with gzip.open(R/'heads.csv.gz','rt') as f:
        data=list(csv.DictReader(f))
    fields=['mean','linear','quadratic','L8','fixed8','Lscaled','scaled','L12','Q12','L16','Q16','L20','Q20']
    by={}
    for r in data:
        x=(r['model'],int(r['n']),int(r['doc']))
        i=(int(r['layer']),int(r['head']))
        bucket=by.setdefault(x,{})
        assert i not in bucket
        bucket[i]=[float(r[k]) for k in fields]
    docs=[];combined={}
    for (m,n,d),g in sorted(by.items()):
        assert len(g)=={'pythia':144,'opt':144,'smol':270}[m]
        arr=np.array(list(g.values()))
        assert (arr>=0).all() and np.isfinite(arr).all()
        assert arr[:,2].max()<=math.exp(2/n)/(3*n)
        rec=dict(model=m,n=n,doc=d,heads=len(g),**dict(zip(fields,arr.mean(0))))
        docs.append(rec)
        combined.setdefault((m,n),[]).append(rec)
    assert len(combined)==9 and len(docs)==288
    save('documents',docs)
    rows=[]
    rng=np.random.default_rng(1411)
    for (m,n),group in combined.items():
        assert len(group)==32
        a=np.array([[r[k] for k in fields] for r in group])
        row=dict(model=m,n=n,rows=group[0]['heads']*32,**dict(zip(fields,a.mean(0))))
        for tag,i,j in [('linear_minus_quad',1,2),('fixed_minus_scaled',4,6),('scaled_minus_linear',6,1)]+[('paired_'+fields[i],i,i+1) for i in range(3,13,2)]:
            diff=a[:,i]-a[:,j]
            means=diff[rng.integers(0,32,(10000,32))].mean(1)
            row[tag]=diff.mean()
            row[tag+'_lo'],row[tag+'_hi']=np.quantile(means,[.025,.975])
            row[tag+'_positive']=sum(diff>0)
        rows.append(row)
    save('models',rows)
    print('Checked',len(data),'head outputs and',len(docs),'document means.')
if __name__=='__main__':
    matrix_checks();witness();cut();heads()
