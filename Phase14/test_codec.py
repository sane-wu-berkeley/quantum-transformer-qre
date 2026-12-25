from codec import Code,Stream,direct
from analyze import save
import numpy as np
from itertools import product
from math import comb,ceil
rng=np.random.default_rng(1414)
def ball(N,d):
    a=rng.normal(size=(N,d))
    return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1.)
def test():
    out=[]
    for h,p,n,L in product([1,2,3],[1,3],[64,129,512],[2,3]):
        eps=.05
        g=n**L
        K=ball(n,h);V=ball(n,p)
        stream=Stream(n,h,p,L,g,eps)
        for k,v in zip(K,V):stream.push(k,v)
        sb=stream.bits*len(stream.s)*p
        for H in [0,1,int(np.sqrt(n)),n//2]:
            N=n-H
            code=Code(n,H,h,p,L,g,eps)
            assert len(code.a)==comb(h+L,L)-1
            payload=code.encode(K[:N],V[:N])
            raw=payload.to_bytes((code.size+7)//8,'big')
            packed=int.from_bytes(raw,'big')
            assert payload==packed
            worst=online=0
            for trial in range(3):
                if trial:
                    keys=np.vstack([K[:N],ball(H,h)])
                    values=np.vstack([V[:N],ball(H,p)])
                else:keys,values=K,V
                for q in ball(8,h):
                    exact=g*direct(keys,values,q)
                    y=code.decode(packed,keys,values[N:],q)
                    assert np.linalg.norm(exact-y)<eps
                    worst=max(worst,np.linalg.norm(exact-y))
                    if trial==0:
                        y=stream.query(K,q)
                        assert np.linalg.norm(exact-y)<eps
                        online=max(online,np.linalg.norm(exact-y))
            out.append(dict(h=h,p=p,n=n,H=H,L=L,epsilon=eps,code_bits=code.size,stream_bits=sb,max_error=worst,max_stream_error=online))
    save('codec',out)
    print(len(out)*24,'one-cut tests,',len(out)*8,'stream tests. Max errors:', max(x['max_error'] for x in out),max(x['max_stream_error'] for x in out))
def growth():
    out=[]
    for h,n in product([1,2,4,8,16,32,64],[256,512,1024]):
        r=n//(2*h)
        K=np.repeat(np.vstack([np.eye(h),-np.eye(h)]),r,0)
        V=ball(h,3); V[0]=[1.,0.,0.]
        V=np.repeat(np.vstack([V,-V]),r,0)
        ref=n*n*direct(K,V,np.eye(h)[0])
        target=n*n*2*r*np.sinh(1/n)/(2*r*np.cosh(1/n)+n-2*r)
        assert abs(np.linalg.norm(ref)-target)<1e-8
        out.append(dict(h=h,n=n,gain=n*n,signal=target,normalized=target*h/n))
    save('growth',out)
if __name__=='__main__':test();growth()
