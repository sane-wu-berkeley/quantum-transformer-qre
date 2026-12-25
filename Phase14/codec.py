"""A finite-message encoder for one cut. Arrays are temporary, only payload survives."""
from itertools import combinations_with_replacement
from math import ceil, factorial, prod, sqrt
import numpy as np

def terms(h,L):
    return [a for j in range(1,L+1) for a in combinations_with_replacement(range(h),j)]

def feature(K,a):
    return np.prod(K[:,a],axis=1)

class Code:
    """Public n,H,h,p,degree,gain,error determine the bit layout, before data."""
    def __init__(self,n,H,h,p,L,g,eps):
        assert 0<=H<=n//2 and min(n,h,p,L,g,eps)>0
        self.n,self.H,self.p,self.g=n,H,p,g
        self.a=terms(h,L)
        self.fact=np.array([prod(factorial(a.count(i)) for i in set(a)) for a in self.a])
        budget=64*len(self.a)*sqrt(p)*g/eps
        # Interval [-2,2], 2^b midpoints, radius 2^(1-b). b=0 means zero.
        weights=[H/n**2]+[n**(-len(a)) for a in self.a]
        self.bits=[max(0,ceil(np.log2(budget*w))) if w else 0 for w in weights]
        if max(self.bits)>50: raise ValueError('Use a higher precision implementation.')
        self.size=sum(self.bits)*p

    def encode(self,K,V):
        assert len(K)==len(V)==self.n-self.H
        mean=V.mean(axis=0)
        stats=[mean]+[(feature(K,a)[:,None]*(V-mean)).mean(0) for a in self.a]
        code=0
        for x,b in zip(stats,self.bits):
            for val in x:
                idx=max(0,min((1<<b)-1,int((val+2)*(1<<b)/4)))
                code=(code<<b)|idx
        assert code.bit_length()<=self.size
        return code

    def decode(self,payload,K,W,q):
        # K includes all n keys. W contains only suffix values.
        assert len(K)==self.n and len(W)==self.H and payload.bit_length()<=self.size
        pos=self.size
        def read(b):
            nonlocal pos
            pos-=b
            return 4*(((payload>>pos)&((1<<b)-1))+.5)/(1<<b)-2
        stats=np.array([[read(b) for _ in range(self.p)] for b in self.bits])
        assert pos==0
        N=self.n-self.H
        ans=np.zeros(self.p)
        for a,div,A in zip(self.a,self.fact,stats[1:]):
            x=feature(K,a)
            c=N/self.n*A + ((x[N:]-x.mean())[:,None]*(W-stats[0])).sum(axis=0)/self.n
            ans+=c*np.prod(q[list(a)])/(div*self.n**len(a))
        return self.g*ans/np.exp((K*q).sum(1)/self.n).mean()

def direct(K,V,q):
    n=len(K)
    tail=np.expm1((K*q).sum(1)/n)
    return (tail[:,None]*(V-V.mean(0))).mean(0)/(1+tail.mean())

class Stream:
    """Exact integer addition of rounded raw products. Clock and keys external."""
    def __init__(self,N,h,p,L,g,eps):
        self.N,self.g,self.p=N,g,p
        self.a=terms(h,L)
        self.scale=max(1,ceil(64*len(self.a)*sqrt(p)*g/(N*eps)))
        self.bits=(2*N*self.scale).bit_length()
        self.s=[[0]*p for _ in range(1+len(self.a))]
    def push(self,k,v):
        for row,a in zip(self.s,[()]+self.a):
            for i,x in enumerate(v):
                row[i]+=round(float(x)*prod(k[j] for j in a)*self.scale)
                assert abs(row[i])<=self.N*self.scale
    def query(self,K,q):
        n=len(K)
        assert n==self.N
        ans=np.zeros(self.p)
        for row,a in zip(self.s[1:],self.a):
            centered=(np.array(row)-feature(K,a).mean()*np.array(self.s[0]))/(self.scale*n)
            denom=prod(factorial(a.count(j)) for j in set(a))
            ans+=centered*prod(q[j] for j in a)/(n**len(a)*denom)
        return self.g*ans/np.exp((K*q).sum(1)/n).mean()
