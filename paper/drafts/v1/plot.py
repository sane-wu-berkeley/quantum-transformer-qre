import numpy as np,matplotlib.pyplot as plt,csv
from pathlib import Path
fig,ax=plt.subplots(1,2,figsize=(8,2.55),layout='constrained')
for model,name,color,marker in [('distil','DistilGPT2','#11657a','o'),('gpt2','GPT-2 Small','#a34320','s')]:
 rows=[r for r in csv.DictReader(open(Path('../../../quantum-transformer-qre/normalization_sensitivity/results')/(model+'_refined256')/'paired.csv')) if r['mode']=='tau']
 grid=sorted(set(float(r['t']) for r in rows))
 for a,k in zip(ax,['predictive_tv_C','delta_nll_A']):
  vals=[np.mean([float(r[k]) for r in rows if float(r['t'])==t]) for t in grid]
  a.plot(grid,vals,marker=marker,ms=3,lw=1.4,color=color,label=name,markerfacecolor='white' if marker=='s' else color)
for i,(a,title,limit) in enumerate(zip(ax,['TV from mean pooling','NLL change from native (nats)'],[.01,.1])):
 a.set_xscale('symlog',linthresh=.001);a.set_xticks([0,.001,.01,.1,1],['0','0.001','0.01','0.1','1'])
 a.set_xlabel('Score multiplier',size=10);a.set_title(title,size=11,loc='left',weight='bold');a.tick_params(labelsize=9);a.spines[['top','right']].set_visible(False)
 a.axhline(limit,color='#555555',ls='--',lw=.8);a.grid(axis='y',alpha=.2)
ax[0].legend(frameon=False,fontsize=9)
fig.savefig('sweep.pdf')
print(len(rows),len(grid))
