"""Inference-only RTX microbenchmarks. No optimization steps or model construction."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent


def timing(fn, reps=20, groups=9):
    for _ in range(8):
        fn()
    torch.cuda.synchronize()
    values = []
    for _ in range(groups):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(reps):
            fn()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end)*1000/reps)
    return dict(median_us=float(np.median(values)), minimum_us=min(values), maximum_us=max(values))


def tensors(path):
    with np.load(path,allow_pickle=False) as t:
        return {key:torch.tensor(t[key],device='cuda') for key in t}


def recurrent(folder):
    import fla
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    z = tensors(folder/'ru_1.npz')
    q,k,v,g,b = [z[key][None].repeat_interleave(1,dim=0).repeat(1,16,*([1]*(z[key].ndim-1))).contiguous()
                 for key in ('rq','rk','rv','rg','rb')]
    q,k,v = (x.bfloat16() for x in (q,k,v))
    out = {'version':str(fla.__version__),'sequence':q.size(1)}
    for parts in (1,2,4):
        values = v.reshape(1,q.size(1),32*parts,-1)
        gg,bb = (x.repeat_interleave(parts,-1) for x in (g,b))
        def call():
            return chunk_gated_delta_rule(q,k,values,gg,bb,use_qk_l2norm_in_kernel=True)[0].reshape_as(v)
        y = call().float()
        if parts == 1:
            ref = y
        assert torch.isfinite(y).all()
        err = float((y-ref).norm()/ref.norm())
        h = float((y[0,:128]-z['rout']).norm()/z['rout'].norm())
        out[str(parts)] = dict(**timing(call),relative_vs_bf16_donor=err,first128_vs_fp32=h)
        print(parts,out[str(parts)],flush=True)
    # Same gates, expanded to the channel-wise layout. Includes no projections.
    from fla.ops.gdn2 import chunk_gdn2
    qr,kr = [x.repeat_interleave(2,dim=2).contiguous() for x in (q,k)]
    gg = g[...,None].expand_as(kr).contiguous()
    bb = b[...,None].expand_as(kr).contiguous().bfloat16()
    def gdn2():
        return chunk_gdn2(qr,kr,v,gg,bb,bb,use_qk_l2norm_in_kernel=True)[0]
    y = gdn2().float()
    assert torch.isfinite(y).all()
    out['gdn2'] = dict(**timing(gdn2),relative_vs_bf16_donor=float((y-ref).norm()/ref.norm()),
                       first128_vs_fp32=float((y[0,:128]-z['rout']).norm()/z['rout'].norm()))
    print('gdn2',out['gdn2'],flush=True)
    return out


def decode(folder):
    z=tensors(folder/'ru_16.npz')
    q=z['q'][-1].reshape(4,4,256).contiguous().bfloat16()
    results={}
    for repeats in (1,16):
        k,v=[z[key].bfloat16().repeat(1,repeats,1) for key in ('k','v')]
        n=k.size(1)
        # Exclude maintenance of the running mean and the transposed key copy.
        # This is intentionally generous to the sparse reference.
        kt=k.mT.contiguous()
        mean=v.float().mean(1,keepdim=True)
        def dense():
            return F.scaled_dot_product_attention(q.reshape(1,16,1,256),k[None],v[None],
                                                  enable_gqa=True).view_as(q)
        def reduced():
            small,dim=q.abs().topk(64,-1)
            part=q.gather(-1,dim)
            cols=kt.gather(1,dim.flatten(1)[...,None].expand(-1,-1,n))
            scale=(small.float().sum(-1)/q.float().abs().sum(-1)).sqrt()*16
            logit=(part.reshape(16,1,64) @ cols.view(16,64,n)).view(4,4,n).float()/scale[...,None]
            approx=logit.softmax(-1)
            take=approx.mean(1).topk(2048,-1,sorted=False).indices
            selected=take[...,None].expand(-1,-1,256)
            ks,vs=k.gather(1,selected),v.gather(1,selected)
            m=approx.gather(2,take[:,None,:].expand(-1,4,-1)).sum(-1,keepdim=True)
            out=F.scaled_dot_product_attention(q.view(1,16,1,256),ks[None],vs[None],enable_gqa=True)
            return (m*out.view_as(q).float()+(1-m)*mean).bfloat16()
        assert torch.isfinite(reduced()).all() and torch.isfinite(dense()).all()
        results[n]=dict(dense=timing(dense),sparq64_mean=timing(reduced))
        print(n,results[n],flush=True)
    return results


@torch.inference_mode()
def run(folder):
    meta=dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),dtype='bf16')
    meta['decode']=decode(folder)
    (HERE/'timing.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    meta['core']=recurrent(folder)
    (HERE/'timing.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    run(p.parse_args().folder)
