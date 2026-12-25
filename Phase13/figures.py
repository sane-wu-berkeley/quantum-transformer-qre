from pathlib import Path
import numpy as np,matplotlib.pyplot as plt
D=Path(__file__).resolve().parent/'results'
r=np.genfromtxt(D/'witness.csv',delimiter=',',names=True)
fig,ax=plt.subplots(1,2,figsize=(8.25,2.8),layout='constrained')
for name,lab,color,m in [('dense_exact','Dense, linear','#b34728','o'),('spike_linear_error','One spike, linear','#375880','^'),('dense_quad_error','Dense, quadratic','#00756c','s')]:
 ax[0].loglog(r['n'],r[name],color=color,marker=m,label=lab,ms=4,lw=1.6)
ax[0].set_xlabel('Visible keys');ax[0].set_title('A    Absolute error after squared gain',size=10,weight='bold',loc='left')
ax[0].legend(frameon=False,fontsize=8,loc='lower left')
p=np.genfromtxt(D/'prediction.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
for j,(law,lab,c,m) in enumerate([('native','Native','#333333','x'),('mean','Mean','#b34728','o'),('linear','Linear','#375880','^'),('quad','Quadratic','#00756c','s')]):
 v=p[p['comparator']==law]
 ax[1].errorbar(np.arange(3)+(j-1.5)*.105,v['tv'],yerr=[v['tv']-v['lo'],v['hi']-v['tv']],fmt=m,color=c,label=lab,ms=5,capsize=2)
ax[1].set_yscale('log');ax[1].set_ylim(3e-5,2);ax[1].set_xlim(-.45,2.45)
ax[1].set_xticks([0,1,2],['Pythia','OPT','SmolLM2'])
ax[1].set_title('B    Prediction TV from rescaled model',size=10,loc='left',weight='bold')
ax[1].legend(frameon=False,ncol=4,fontsize=7.5,loc='upper center',bbox_to_anchor=(.5,-.09),columnspacing=.65,handletextpad=.15)
for a in ax:
 a.tick_params(labelsize=8.5);a.grid(axis='y',alpha=.18);a.spines[['top','right']].set_visible(False)
fig.savefig(D/'comparison.pdf')
