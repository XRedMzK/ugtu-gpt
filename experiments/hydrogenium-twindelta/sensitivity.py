"""Fixed opposing perturbations on two halves of V. Inference only."""
import json
import time
from functools import partial
from safetensors import safe_open
import torch

from probe import (CONFIG, HERE, MODEL, FULL, CHUNK, hf, inputs, signature,
                   load, layer_at, recurrence, qkv, dense, finish)
from recurrence import gain
from cascade import compare


def change(q,k,v,g,beta,*,mode,delta,**kwargs):
    # For both halves z = logit(beta) + d, write_logit = z + gamma.
    shape = (*beta.shape,2)
    shift = beta.new_tensor([delta,-delta]).expand(shape)
    base = beta[...,None].expand(shape)
    b = base if mode=='write' else base*gain(base,shift)
    gamma = {'both':0.,'write':1.,'erase':-1.}[mode]*shift
    scaled = v.unflatten(-1,(2,64))*gain(b,gamma)[...,None]
    y,_ = CHUNK(q,k,scaled.flatten(2,3),g=g.repeat_interleave(2,-1),
                beta=b.flatten(2,3),**kwargs)
    return y.reshape_as(v),None


@torch.inference_mode()
def run():
    start = time.monotonic()
    device = 'cuda'
    cases = ('ru_late','en_late')
    ids,h,rope=inputs(cases,device)
    cascade=json.loads((HERE/'cascade.json').read_text())
    for c in cases:
        assert signature(ids[c])==cascade['donor_sha256_inputs_and_target'][c]
    data=dict(cases=cases,scored_per_input=512,results={})
    rules={'full':None}
    for size in (.01,.1):
        for mode in ('both','write','erase'):
            rules[f'{mode}_{size}']=partial(change,mode=mode,delta=size)
    streams={c:dict.fromkeys(rules,h[c]) for c in cases}
    for i in range(1,33):
        layer=layer_at(i,device)
        for c in cases:
            for m,rule in rules.items():
                x=streams[c][m]
                if i not in FULL:
                    x=recurrence(layer,x,rope,rule=rule)
                else:
                    q,k,v,g=qkv(layer,x,rope)
                    x=finish(layer,x,dense(q,k,v),g)
                streams[c][m]=x
        del layer
        if i in FULL:
            print('layer',i,'seconds',round(time.monotonic()-start,1),flush=True)
    norm=hf.Qwen3_5RMSNorm(4096,eps=CONFIG.rms_norm_eps).to(device)
    norm.weight.copy_(load('norm.weight'))
    path=MODEL/json.loads((MODEL/'model.safetensors.index.json').read_text())['weight_map']['lm_head.weight']
    with safe_open(path,framework='pt',device='cpu') as sf:
        head=sf.get_tensor('lm_head.weight').to(device,dtype=torch.float32)
    for c in cases:
        row=compare(streams[c],ids[c],head,norm,check_prefix=False)
        assert abs(row['full']['nll']-cascade['results'][c]['full']['nll'])<2e-5
        data['results'][c]=row
        print(c,{m:round(scores['kl'],7) for m,scores in row.items()})
    data['seconds']=round(time.monotonic()-start,2)
    (HERE/'sensitivity.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    torch.set_num_threads(5)
    run()
