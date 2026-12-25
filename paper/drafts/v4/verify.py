"""Finite checks of the interpolation argument and numerical examples."""
from itertools import product
from math import comb, factorial, ceil, prod
import csv
import numpy as np
with open('interpolation.csv','w') as f:
 w=csv.writer(f,lineterminator='\n')
 w.writerow(['h','s','nodes','n','scaled_min_eigenvalue','lower_bound'])
 for h,s in product([1,2,3],[1,2,3]):
  nodes=np.array([a for a in product(range(s+1),repeat=h) if sum(a)<=s])
  X=nodes/s;D=len(X)
  assert D==comb(h+s,s)
  U=np.array([[np.prod(x**a)/np.sqrt(prod(factorial(int(k)) for k in a)) for a in nodes] for x in X])
  low=np.linalg.svd(U,compute_uv=False)[-1]**2
  assert low>0
  for n in [32,64,128]:
   E=np.exp(X@X.T/n)
   b=np.linalg.eigvalsh(E)[0]*n**s
   assert b>=low*.999
   w.writerow([h,s,D,n,b,low])
def t(m):return .002*(11*ceil(128*m/1000)+ceil(m/1000))
assert t(65039)<=183.299<t(65040)
assert [round(t(m),2) for m in [23918,65039,265752,2391765]]==[67.41,183.28,748.91,6740.]
assert max((261*n-66)/(435*c) for n,c in [(256,284580),(512,443428),(1024,736100)])<.000835
print('27 interpolation checks and two resource calculations passed')
