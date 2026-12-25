"""Optional. Run in the repository root with the local Phase 11 CPU environment."""
import os, sys, json, csv, gzip
from pathlib import Path
os.environ['QC_NO_RPC']='1'
sys.path.insert(0,'Phase11C')
import phase11c as c
import torch
OUT=Path('Phase14/results')
class Capture(c.Intervention):
    def __init__(self):
        super().__init__('t1.0')
        self.rows=[]
    def att(self,module,query,key,value,attention_mask,scaling,dropout=0.,**kw):
        ans=super().att(module,query,key,value,attention_mask,scaling,dropout,**kw)
        g=query.shape[1]//key.shape[1]
        def unit(a):
            a=a.double()
            return a/a.norm(dim=-1,keepdim=True).clamp_min(1e-30)
        k=unit(key).repeat_interleave(g,1)
        v=unit(value).repeat_interleave(g,1)
        for n in (64,128,256):
            q=unit(query[:,:,n-1:n,:])
            K,V=k[:,:,:n],v[:,:,:n]
            z=(q@K.transpose(-2,-1))/n
            assert z.abs().max()<=1.00000000001/n
            centered=V-V.mean(-2,keepdim=True)
            def gain(tail):
                return n*n*(tail@centered)/(n+tail.sum(-1,keepdim=True))
            exact=gain(z.expm1())
            direct=n*n*((z.softmax(-1)@V)-V.mean(-2,keepdim=True))
            assert (exact-direct).abs().max()<1e-9
            t=z+z.square()/2
            approx=gain(t)
            M=K.transpose(-2,-1)@centered/n
            assert M.abs().max()<1.999
            def rounded(bits):
                step=4/(2**bits)
                e=(M/step).round().clamp(-2**(bits-1),2**(bits-1)-1)*step-M
                delta=n*n*(q@e)
                return [gain(z)+delta/(n+z.sum(-1,keepdim=True)),approx+delta/(n+t.sum(-1,keepdim=True))]
            vals=[torch.zeros_like(exact),gain(z),approx]
            for bits in [8]+[b+n.bit_length()-1 for b in [8,12,16,20]]:
                vals.extend(rounded(bits))
            errors=torch.stack([(x-exact).norm(dim=-1).squeeze(-1) for x in vals],dim=-1)
            assert torch.isfinite(errors).all() and (errors[...,2]<=torch.exp(torch.tensor(2/n))/(3*n)).all()
            assert (errors[...,1]<=torch.exp(torch.tensor(2/n))).all()
            self.rows.append((self.n-1,n,errors.tolist()))
        return ans
@torch.inference_mode()
def run():
    c.verify()
    anchors=[r for r in json.loads((c.AS/'inputs.json').read_text()) if r['corpus']=='news']
    meta={r['doc']:r for r in json.loads((c.OUT/'anchors.json').read_text()) if r['corpus']=='news'}
    assert len(anchors)==32
    print(torch.__version__,flush=True)
    with gzip.open(OUT/'heads.csv.gz','wt',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['model','doc','layer','head','n','mean','linear','quadratic','L8','fixed8','Lscaled','scaled','L12','Q12','L16','Q16','L20','Q20'])
        for m in c.MODELS:
            model=c.model(m)
            for start in range(0,32,4):
                batch=anchors[start:start+4]
                for row in batch:
                    assert c.input_hash(row['models'][m]['ids'])==meta[row['doc']]['models'][m]['prefix_sha256']
                x=torch.tensor([r['models'][m]['ids'] for r in batch])
                def logits():
                    core=model.gpt_neox if m=='pythia' else model.model
                    return model.get_output_embeddings()(core(x,use_cache=False).last_hidden_state[:,-1])
                native=logits()
                a=Capture()
                with a.apply(m): patched=logits()
                diff=(native-patched).abs().max().item()
                assert diff<0.0005 and a.n==model.config.num_hidden_layers
                for layer,n,scores in a.rows:
                    for r,rows in zip(batch,scores):
                        for h,err in enumerate(rows):
                            w.writerow([m,r['doc'],layer,h,n,*err])
                print(m,start+4,a.n,diff,flush=True)
            del model
if __name__=='__main__':run()
