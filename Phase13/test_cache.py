from cache import Moments
import numpy as np
rng=np.random.default_rng(22)
calls=0
for window in [13,80]:
    kv=rng.uniform(-1,1,(80,9))
    for degree in (0,1,2):
        cache=Moments(5,4,degree)
        for t,row in enumerate(kv):
            cache.change(row[:5],row[5:])
            if t>=window:
                prev=kv[t-window];cache.change(prev[:5],prev[5:],-1)
            a=kv[max(0,t+1-window):t+1]
            q=rng.uniform(-1,1,5)/(5*len(a))
            z=a[:,:5]@q
            w=[np.ones(len(a)),1+z,1+z+z*z/2][degree]
            expected=w@a[:,5:]/w.sum()
            for g in [None,len(a)**2]:
                target=expected if g is None else g*(expected-a[:,5:].mean(0))
                assert np.max(abs(cache.query(q,g)-target))<2e-11
                calls+=1
print(calls,'growing and sliding-window comparisons passed')
