"""Independent small cases and cross-checks for the report. Run after analyze.py and test_codec.py."""
import csv,math
from pathlib import Path
import numpy as np
from codec import Code
from itertools import product
R=Path(__file__).resolve().parent/'results'
def rows(k):
    with (R/(k+'.csv')).open() as f:
        return list(csv.DictReader(f))
def check():
    assert len(rows('matrix'))==27 and len(rows('growth'))==21
    a=rows('codec')
    assert len(a)==144
    assert max(float(x['max_error']) for x in a)<.000819
    assert max(float(x['max_stream_error']) for x in a)<.000421
    a=rows('witness')
    assert len(a)==33
    for x in a:
        n=int(x['n'])
        if x['case']=='even':
            assert abs(float(x['exact'])-(n*math.tanh(.5/n))**2)<1e-13
        if x['case']=='skew' and n>1024:
            assert abs(n*float(x['mae_quad'])-1/128)<1e-5
    a=rows('models')
    assert sum(int(x['rows']) for x in a)==53568
    for x in a:
        assert int(x['linear_minus_quad_positive'])==32
        assert int(x['paired_L12_positive'])==32
        if x['n']=='256':
            assert float(x['fixed8'])>float(x['L8'])
            assert float(x['paired_L12_lo'])>0
    a=rows('cut')
    assert len(a)==120
    for x in a:
        if x['method']=='adaptive' and int(x['H'])*2==int(x['n']):
            assert float(x['median'])<.005 and float(x['maximum'])<.011
    # Directly sum softmax for the constant-prefix example on page 3.
    for n,H in product([32,128,512],[0,1,8,16]):
        z=[0.]*(n-H)+[1/n]*H
        mu=(n-H)/math.fsum(map(math.exp,z))
        ref=n*n*(mu-(n-H)/n)
        a=(n-H)/n;b=H/n
        expected=-n*n*a*b*math.expm1(1/n)/(a+b*math.exp(1/n))
        assert abs(ref-expected)<1e-9
    # Centered first matrix rounding: independently expand the polynomial
    # second moment by coordinate pairs and compare with the capture shortcut.
    rng=np.random.default_rng(1442)
    for n,bits in product([64,128,256],[8,16,20,28]):
        def unit(x):
            return x/np.linalg.norm(x,axis=-1,keepdims=True)
        K=unit(rng.normal(size=(n,5)));V=unit(rng.normal(size=(n,3)))
        q=unit(rng.normal(size=5)); v=V-V.mean(0)
        z=(K*q).sum(1)/n
        A=np.einsum('ni,nj->ij',K,v)/n
        B=np.einsum('ni,nj,nk->ijk',K,K,v)/n
        step=4/2**bits
        Q=np.rint(A/step)*step
        for d in [1,2]:
            t=z+(d-1)*z*z/2
            shortcut=n*n*((t[:,None]*v).sum(0)+(q[:,None]*(Q-A)).sum(0))/(n+t.sum())
            raw=n*np.einsum('i,ij->j',q,Q)+(d-1)*np.einsum('i,j,ijk->k',q,q,B)/2
            np.testing.assert_allclose(shortcut,raw/(1+t.mean()),atol=2e-12,rtol=1e-12)
    # Count bits using the exact public layout. In this scalar, degree-three
    # example the first and mean scales each double with the length.
    for Hfactor,slope in [(0,1),(.5,2)]:
        size=[Code(n,int(Hfactor*n),1,1,3,n*n,.1).size for n in (2**i for i in range(13,19))]
        assert (np.diff(size)==slope).all()
    print('All report, scale, constant-prefix and independent tensor checks passed.')
if __name__=='__main__':check()
