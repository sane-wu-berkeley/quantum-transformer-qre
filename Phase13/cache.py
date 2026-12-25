"""Reference degree 0, 1 or 2 causal attention using sufficient statistics."""
import numpy as np

class Moments:
    def __init__(self, d, dv, degree=1):
        assert degree in (0,1,2)
        self.d,self.dv,self.degree=d,dv,degree
        self.state=np.zeros((1+(d if degree else 0)+(d*(d+1)//2 if degree==2 else 0),dv+1))
        if degree==2:self.i,self.j=np.triu_indices(d)
        self.n=0

    def phi(self,x):
        x=np.asarray(x,dtype=float)
        assert x.shape==(self.d,)
        if not self.degree:return np.ones(1)
        if self.degree==1:return np.r_[1.,x]
        return np.r_[1.,x,x[self.i]*x[self.j]*np.where(self.i==self.j,2**-.5,1.)]

    def change(self,k,v,sign=1):
        # Caller supplies the evicted item. The cache keeps no token history.
        assert sign in (-1,1) and self.n+sign>=0
        assert np.shape(v)==(self.dv,)
        self.state+=sign*np.outer(self.phi(k),np.r_[1.,v])
        self.n+=sign

    def query(self,q,gain=None):
        # Include all scale factors in q. Caller checks score domain.
        if not self.n:raise ValueError('empty cache')
        f=self.phi(q)
        total=f@self.state
        if total[0]<=0:raise ValueError('nonpositive denominator')
        if gain is None:return total[1:]/total[0]
        tail=f[1:]@self.state[1:]
        mean=self.state[0,1:]/self.n
        return gain*(tail[1:]-tail[0]*mean)/total[0]
