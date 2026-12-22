"""Measure sensitivity of fixed, causal recurrences on every original GDN layer."""
import argparse
import json
import math
import time

import numpy as np
import torch
from probe import CASES, REC, HERE, Path, CHUNK

RULES=('tied','gdn2_key','pkda','matched_pkda','matched_pre_gdn2','symmetric_atk','split_v_active')


def gain(beta,delta):
    # A shift of delta in the write logit, avoiding a direct division by beta.
    assert beta.shape==delta.shape
    return delta.exp()/(1+beta*delta.expm1())


def measure(x):
    q,k,v,g,b,ref = [x[s] for s in ('rq','rk','rv','rg','rb','rout')]
    bsz,t,h,d=v.shape
    def normalized(y):
        return (y*torch.rsqrt(y.square().sum(-1,keepdim=True)+1e-6)).repeat_interleave(2,dim=2)
    qn,kn=normalized(q), normalized(k)
    # Sensitivity probes, not predictions of any trained gate.
    sign = torch.tensor([1.,-1.],device=v.device)
    delta=sign*math.log(2)
    sb=b[...,None]*gain(b[...,None].expand(-1,-1,-1,2),delta.expand(bsz,t,h,2))
    wr=gain(sb,-delta.expand_as(sb))
    active_v=v.unflatten(-1,(2,64))*wr[...,None]
    def split(val,coeff):
        result=CHUNK(q,k,val.reshape(bsz,t,64,64),g=g.repeat_interleave(2,-1),
                     beta=coeff.reshape(bsz,t,64),use_qk_l2norm_in_kernel=True)[0]
        return result.reshape_as(v)
    tied=split(v,b.repeat_interleave(2,-1))
    shifted=split(active_v,sb)
    delta_key=delta.repeat(d//2)
    u=kn.double()
    a=torch.zeros_like(u[:,0])
    stats=[]
    for key in u.unbind(1):
        a=.99*a+.5*key.square()
        r=(a+1e-6).log()+.2
        stats.append((-math.log(1.5)*r/(1+r.abs())).exp())
    mk=u*torch.stack(stats,1)
    beta=b.double()[...,None]
    key_beta=beta*gain(beta.expand_as(u),delta_key.double().expand_as(u))
    key_erase=key_beta*u
    base_erase=beta*u
    dot=lambda x,y:(x*y).sum(-1,keepdim=True)
    safe=lambda s:s.clamp_min(1e-28)
    matched=mk*(dot(u,u)/safe(dot(u,mk)))
    pre=mk*(dot(key_erase,u)/safe(dot(key_erase,mk)))
    sym=mk*(dot(u,u)/safe(dot(mk,mk))).sqrt()
    assert torch.allclose(dot(key_erase,u),dot(key_erase,pre),atol=1e-10)
    # Homogeneous state operators A = exp(g) (I - direction @ erase^T).
    # In the split experiment the scalar coefficient differs across columns.
    def spectral(direction,erase):
        p=dot(direction,erase)
        tr=2-2*p+dot(direction,direction)*dot(erase,erase)
        norm=((tr+(tr.square()-4*(1-p).square()).clamp_min(0).sqrt())*.5).sqrt()
        return norm.squeeze(-1)*g.double().exp()
    directions=[u,u,mk,matched,pre,sym,u]
    erases=[base_erase,key_erase,base_erase,base_erase,key_erase,sym*beta,u]
    norms=[spectral(direction,erase) if 0<i<5 else g.double().exp()
           for i,(direction,erase) in enumerate(zip(directions,erases))]
    norms=torch.stack(norms)
    # Split values use a different coefficient per column for the erase term.
    dirs=torch.stack(directions).float()
    reads=torch.stack(erases).float()
    states=v.new_zeros(len(RULES),bsz,h,d,d)
    log=[]
    col_erase=sb.repeat_interleave(64,dim=-1)
    for i in range(t):
        states*=g[:,i].exp()[...,None,None]
        past=(reads[:,:,i].unsqueeze(-2)@states).squeeze(-2)
        past[-1]*=col_erase[:,i]
        values=v[:,i]*b[:,i,:,None]
        states+=dirs[:,:,i,...,None]*(values-past).unsqueeze(-2)
        log.append(((qn[:,i]/math.sqrt(d)).unsqueeze(-2)@states).squeeze(-2))
    y=torch.stack(log,2)
    assert torch.isfinite(y).all()
    def relative(val,base):
        return torch.linalg.vector_norm(val-base,dim=(-3,-2,-1))/torch.linalg.vector_norm(base,dim=(-3,-2,-1))
    moved=relative(y,ref)
    transfer=relative(tied,ref)
    formula=relative(shifted,y[-1])
    assert max(float(moved[0].max()),float(transfer.max()),float(formula.max()))<2e-5
    return dict(relative_l2={name:out.tolist() for name,out in zip(RULES,moved)},
                split_transfer=transfer.tolist(),split_active_check=formula.tolist(),
                norm_gt_one={name:int((row>1+1e-6).sum()) for name,row in zip(RULES,norms)},
                max_norm={name:float(row.max()) for name,row in zip(RULES,norms)},
                count=norms[0].numel())


@torch.inference_mode()
def run(folder,device):
    start=time.monotonic()
    report={'cases':CASES,'steps':128,'layers':{},'aggregate':{}}
    for i in REC:
        samples=[]
        for c in CASES:
            with np.load(folder/f'{c}_{i}.npz',allow_pickle=False) as t:
                samples.append({key:t[key] for key in t})
        x={k:torch.tensor(np.stack([s[k] for s in samples]),device=device) for k in samples[0]}
        report['layers'][i]=measure(x)
        if i%4==3:
            print(i,round(time.monotonic()-start,1),flush=True)
    stats=list(report['layers'].values())
    for name in RULES:
        errors=np.array([row['relative_l2'][name] for row in stats])
        peak=max(row['max_norm'][name] for row in stats)
        fraction=sum(row['norm_gt_one'][name] for row in stats)/sum(row['count'] for row in stats)
        report['aggregate'][name]=dict(mean_rel_pct=100*float(errors.mean()),max_rel_pct=100*float(errors.max()),
                                       expansion_pct=100*fraction,max_transition_norm=peak)
    report['max_split_transfer']=max(max(row['split_transfer']) for row in stats)
    report['max_split_active_check']=max(max(row['split_active_check']) for row in stats)
    report['count']=sum(row['count'] for row in stats)
    report['seconds']=round(time.monotonic()-start,1)
    print(report['aggregate'])
    (HERE/'recurrence.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--device',default='cuda')
    args=p.parse_args()
    torch.set_num_threads(5)
    run(args.folder,args.device)
