"""From the QRE repository root, using the Phase 11 environment."""
import sys, json,csv
from pathlib import Path
sys.path.insert(0,'Phase11C')
import phase11c as c
import torch
D=Path('Phase13/data')
class Project(c.Intervention):
 def att(self,module,query,key,value,attention_mask,scaling,dropout=0.,**kw):
  assert not module.training and dropout==0 and query.shape[-2:]==(256,64)
  self.n+=1
  g=query.size(1)//key.size(1)
  k=key.repeat_interleave(g,1).double()
  v=value.repeat_interleave(g,1)
  q=query.double()
  f=lambda a:a.square().sum(-1).cumsum(-1).sqrt()
  den=f(q)*f(k)
  assert den.min()>0
  z=((q@k.transpose(-1,-2))/den.unsqueeze(-1)).tril()
  assert z.abs().max()<=1+1e-10
  if self.name=='projected':
   x=z[:,:,-1,:]
   p=x.softmax(-1);l=1+x;l=l/l.sum(-1,True)
   tv=(p-l).abs().sum(-1)/2
   bound=.5*(x.amax(-1,keepdim=False).clamp_min(0)-x.mean(-1)).exp()*x.square().mean(-1)
   assert (tv<=bound+1e-13).all()
   self.obs.append(torch.stack([tv,bound,x.square().sum(-1)],-1))
   a=z.exp()
  elif self.name=='linear':a=1+z
  elif self.name=='quad':a=1+z+.5*z.square()
  else:assert self.name=='mean';a=torch.ones_like(z)
  a=a.tril()
  assert (a.sum(-1)>0).all()
  p=(a/a.sum(-1,True)).to(value.dtype)
  return (p@v).transpose(1,2).contiguous(),p
@torch.inference_mode()
def run():
 c.verify()
 ds=[r for r in json.loads((c.AS/'inputs.json').read_text()) if r['corpus']=='news']
 assert len(ds)==32
 meta=json.loads((c.OUT/'anchors.json').read_text())
 for m in c.MODELS:
  model=c.model(m)
  with (D/(m+'.csv')).open('w') as out,(D/(m+'_rows.csv')).open('w') as heads:
   w=csv.writer(out);u=csv.writer(heads)
   w.writerow(['doc','law','tv','delta_nll','flip'])
   u.writerow(['doc','layer','head','tv','bound','energy'])
   for i in range(0,32,4):
    b=ds[i:i+4]
    ids=torch.tensor([a['models'][m]['ids'] for a in b])
    y=torch.tensor([a['models'][m]['target'] for a in b])
    for a in b:
     ref=next(h for h in meta if h['corpus']=='news' and h['doc']==a['doc'])['models'][m]
     assert c.input_hash(a['models'][m]['ids'])==ref['prefix_sha256'] and ref['target']==a['models'][m]['target']
    def forward():
     core=model.gpt_neox if m=='pythia' else model.model
     h=core(ids,use_cache=False).last_hidden_state[:,-1]
     return model.get_output_embeddings()(h).double().log_softmax(-1)
    native=forward()
    with c.Intervention('t1.0').apply(m): assert (native-forward()).abs().max()<.0005
    for law in ['projected','linear','quad','mean','native']:
     if law=='native':lp=native
     else:
      a=Project(law)
      with a.apply(m):lp=forward()
      assert a.n==model.config.num_hidden_layers and torch.isfinite(lp).all()
     if law=='projected':
      base=lp
      for layer,arr in enumerate(a.obs):
       for j,rows in enumerate(arr.tolist()):
        for head,rec in enumerate(rows):u.writerow([b[j]['doc'],layer,head,*rec])
      continue
     for j,r in enumerate(b):
      w.writerow([r['doc'],law,float((base[j].exp()-lp[j].exp()).abs().sum()/2),float(base[j,y[j]]-lp[j,y[j]]),int(base[j].argmax()!=lp[j].argmax())])
    print(m,i+4,flush=True)
  del model
run()
