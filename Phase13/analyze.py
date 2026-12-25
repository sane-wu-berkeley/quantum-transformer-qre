"""Offline audit. Needs NumPy only. No weights or network required."""
from pathlib import Path
import csv, math
import numpy as np
D=Path(__file__).resolve().parent
def read(name):
 with (D/'data'/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def write(name,header,rows):
 with (D/'results'/(name+'.csv')).open('w') as f:
  w=csv.writer(f,lineterminator='\n');w.writerow(header.split());w.writerows(rows)
rng=np.random.default_rng(1313)
pred=[];heads=[]
for m,h in [('pythia',144),('opt',144),('smol',270)]:
 rows=read(m);r=read(m+'_rows')
 assert len(r)==h*32 and len(rows)==128
 tv,b,e=np.array([[float(i[k]) for i in r] for k in ('tv','bound','energy')])
 assert np.all(tv<=b+1e-13) and max(e)<=1+1e-10
 heads.append([m,len(r),tv.mean(),max(tv),b.mean(),max(b),max(e)])
 docs=sorted(set(t['doc'] for t in rows));assert len(docs)==32
 ix=rng.integers(32,size=(10000,32))
 for law in ['native','mean','linear','quad']:
  p={v['doc']:v for v in rows if v['law']==law}
  a=np.array([[float(p[d][k]) for k in ('tv','delta_nll','flip')] for d in docs])
  assert np.isfinite(a).all()
  pred.append([m,law,a[:,0].mean(),*np.quantile(a[ix,0].mean(1),[.025,.975]),a[:,1].mean(),int(a[:,2].sum())])
write('prediction','model comparator tv lo hi delta_nll flips',pred)
write('heads','model count mean_tv max_tv mean_ceiling max_ceiling max_energy',heads)
res=[]
for d in read('kerger_diagnostics'):
 n=int(d['n']);g=float(d['gain']);r=float(d['max_score_norm']);law=d['rule']
 assert r<=1.0001
 # Bounds for normalized vector errors, averaged over probed rows
 # if r is barely >1 use measured nonnegativity of 1+z.
 assert float(d['negative_linear'])==0 and float(d['guarded'])==0
 c=g*math.exp(r*(1+1/math.sqrt(n)))*r**2/n
 parts=[]
 for alg in ['exact','taylor','mean']:
  group=[i for i in read('kerger_metrics') if i['rule']==law and int(i['n'])==n and i['inference']==alg]
  assert len(group)==3 and sum(int(i['targets']) for i in group)==6144
  parts.extend([np.mean([float(i['accuracy']) for i in group]),np.mean([float(i['tv']) for i in group]),sum(int(i['flips']) for i in group)])
 res.append([law,n,d['probe_rows'],r,g,c,c*r/3,*parts])
write('probes','rule n rows r_max avg_gain linear_ceiling quadratic_ceiling exact_acc exact_tv exact_flips linear_acc linear_tv linear_flips mean_acc mean_tv mean_flips',res)
# With n=4m+1, m positive scores, m negative scores and 2m zero scores in memory.
pairs=[]
for m in [4,16,64,256,1024,4096,16384,65536]:
 n=4*m+1;a=1/(math.sqrt(3)*n);v=1/math.sqrt(3)
 f=4*m*math.sinh(a/2)**2
 y=n*n*v*f/(n+f)
 q=n*n*v*m*a*a/(n+m*a*a)
 # one spike, rest balanced with mean zero
 z=1/(math.sqrt(2)*n);r=math.expm1(z)
 s=n*n/math.sqrt(2)*r/(n+r)
 t=n*n/math.sqrt(2)*z/(n+z)
 assert abs(y-q)<=math.exp(a)*n*n*a**3/3
 pairs.append([n,y,0,q,abs(y-q),s,t,abs(s-t)])
write('witness','n dense_exact dense_linear dense_quad dense_quad_error spike_exact spike_linear spike_linear_error',pairs)
# Check streaming moments and all three degree bounds on finite prefixes.
def features(x):
 i,j=np.triu_indices(len(x))
 return np.r_[1.,x,x[i]*x[j]*np.where(i==j,2**-.5,1.)]
checks=0;maxgap=0
for width in (1,4,9):
 for trial in range(12):
  T=features(np.zeros(width)).size;cache=np.zeros((T,6))
  K=rng.standard_normal((64,width));V=rng.standard_normal((64,5))
  for n,(k,v) in enumerate(zip(K,V),1):
   cache+=np.outer(features(k),np.r_[1.,v])
   q=rng.standard_normal(width)
   z=K[:n]@q;q*=rng.uniform(.001,.99)/max(abs(z));z=K[:n]@q
   p=np.exp(z);p/=sum(p)
   for j,l in enumerate([1,width+1,T]):
    w=[np.ones(n),1+z,1+z+.5*z*z][j];w/=sum(w)
    b=math.exp(max(0,max(z))-np.mean(z))*np.mean(abs(z)**(j+1))/math.factorial(j+1)
    assert sum(abs(w-p))/2<=b+1e-13
    out=features(q)[:l]@cache[:l]
    diff=max(abs(out[1:]/out[0]-w@V[:n]));maxgap=max(diff,maxgap)
    assert diff<1e-11
    checks+=1
for m in (1,3,16,64):
 n=4*m+1
 K=np.r_[np.ones(m),-np.ones(m),np.zeros(2*m+1)]/np.sqrt(3)
 V=np.r_[np.ones(2*m),-np.ones(2*m),0.]/np.sqrt(3)
 assert abs(V.sum())<1e-12 and abs(K@V)<1e-12
 assert np.all(1/3+K[:-1]**2+V[:-1]**2<=1+1e-15)
 z=K/n
 assert np.exp(z)@V>0 and np.exp(z)@(-V)<0
print(checks,'prefix checks, max absolute coordinate discrepancy',maxgap)
# General lower bound. Test equal moments exactly as integers before scaling.
from decimal import Decimal,localcontext
rows=[]
with localcontext() as ctx:
 ctx.prec=90
 D3=Decimal(3).sqrt()
 for degree in range(7):
  r=degree+1
  for n in (257,1024,8193):
   m=(n-1)//(2**r)
   w=[m*math.comb(r,j) for j in range(r+1)]
   sign=[(-1)**(r-j) for j in range(r+1)]
   for ell in range(r):
    assert sum(w[j]*sign[j]*(2*j-r)**ell for j in range(r+1))==0
   a=1/(D3*n)
   E=[(a*(2*j-r)/r).exp() for j in range(r+1)]
   Z=sum(w[j]*E[j] for j in range(r+1))+n-m*2**r
   y=sum(sign[j]*w[j]*E[j] for j in range(r+1))/D3/Z
   exact=m*(-a).exp()*((2*a/r).exp()-1)**r/D3/Z
   assert abs(y/exact-1)<Decimal('1e-45') and y>0
   rows.append([degree,n,float(y),float(y*n**r),float(1/(D3*(D3*r)**r))])
write('degree','degree n gap_half normalized asymptote',rows)
print(len(rows),'equal-moment pairs verified')
