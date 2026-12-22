"""Causal multi-layer intervention on the unchanged checkpoint, in FP32."""
import argparse
import json
import time

import torch
from safetensors import safe_open
from probe import (CONFIG, HERE, MODEL, N, Path, TEST, FULL, hf, inputs, signature,
                   load, layer_at, recurrence, qkv, dense, finish)
from selectors_gqa import BUDGET, make_index, approximate, topmask


def sparse(q, k, v, method):
    n = k.size(1)
    result = [dense(q[:, :BUDGET],k[:, :BUDGET],v[:, :BUDGET])]
    correction = method.endswith('_mean')
    family = tuple(tag for tag in ('pca','kq') if method.startswith(tag))
    index = make_index(q[:, :BUDGET],k,family)
    pos = torch.arange(n,device=q.device)
    if correction:
        means = v.cumsum(1)/(pos[:,None]+1)
    for start in range(BUDGET,n,256):
        end = min(start+256,n)
        t = end-start
        future = pos[:end] > pos[start:end, None]
        query = q[:, start:end].reshape(4,-1,256)
        keys = k[:, :end]
        approx = approximate(method,query,keys,index).view(4,4,t,end)
        prob = approx.masked_fill_(future,-torch.inf).softmax(-1)
        choose = topmask(prob.mean(1).masked_fill_(future,-torch.inf))
        dots = (query @ keys.mT).view(4,4,t,end)/16
        selected = dots.masked_fill_(~choose[:,None],-torch.inf).softmax(-1)
        y = (selected.flatten(1,2) @ v[:, :end]).view(4,4,t,256)
        if correction:
            mass = (prob*choose[:,None]).sum(-1,keepdim=True)
            y = mass*y + (1-mass)*means[:,None,start:end]
        result.append(y.flatten(0,1))
    return torch.cat(result, dim=1)


def compare(states, target, head, norm, check_prefix=True):
    # Every fourth position of the final 2048 tokens. Include the last token's target.
    positions = torch.arange(N-2048+3,N,4,device=head.device)
    labels = target[1:].to(head.device)[positions]
    ref = states['full']
    output = {}
    for method, x in states.items():
        e = float((x[:, :BUDGET]-ref[:, :BUDGET]).norm()/ref[:, :BUDGET].norm())
        if check_prefix:
            assert e < 2e-5, (method,e)
        output[method] = dict(prefix_error=e, nll=0.,kl=0.,agree=0)
    for chunk,gold in zip(positions.split(64),labels.split(64)):
        for method,x in states.items():
            logp = (norm(x[0,chunk]) @ head.mT).log_softmax(-1)
            if method == 'full':
                base = logp
            out = output[method]
            out['nll'] -= float(logp.gather(1,gold[:,None]).double().sum())
            out['kl'] += float((base.exp()*(base-logp)).double().sum())
            out['agree'] += int((logp.argmax(-1)==base.argmax(-1)).sum())
    for method,out in output.items():
        out['kl'] /= positions.numel()
        out['nll'] /= positions.numel()
        out['delta_nll'] = out['nll']-output['full']['nll']
        out['top1_pct'] = 100*out['agree']/positions.numel()
    return output


@torch.inference_mode()
def run(device):
    timer = time.monotonic()
    report = json.loads((HERE/'attention.json').read_text())
    # Replay the same interventions on new texts, even if a different method wins there.
    errors = report['macro']['dev']['long']['l2_pct']
    winner = min((m for m in errors if m != 'oracle'),key=errors.get)
    variants = ('full','split_v','kq128_mean','sparq64_mean','sparq64')
    print('variants',variants)
    cases = TEST+('ru_late','en_late')
    ids, h, rope = inputs(cases,device)
    for c in TEST:
        assert signature(ids[c][:-1])==report['metadata']['input_sha256'][c]
    data = dict(n=N,scored_per_input=512,donor_sha256_inputs_and_target={c:signature(seq) for c,seq in ids.items()},
                original_shortlist=report['selected'],all_dev_winner=winner,results={})
    streams = {c:{m:h[c] for m in variants} for c in cases}
    head_path = MODEL/json.loads((MODEL/'model.safetensors.index.json').read_text())['weight_map']['lm_head.weight']
    assert head_path.is_file()
    for i in range(1,33):
        layer = layer_at(i,device)
        for c in cases:
            for m in (variants if i>=4 else ['full','split_v']):
                x = streams[c][m]
                if i not in FULL:
                    x = recurrence(layer,x,rope,split=m=='split_v')
                else:
                    q,k,v,g = qkv(layer,x,rope)
                    y = dense(q,k,v) if m in ('full','split_v') else sparse(q,k,v,m)
                    x = finish(layer,x,y,g)
                streams[c][m] = x
                if i==3 and m=='full':
                    streams[c].update({name:x for name in variants if name!='split_v'})
        del layer
        if i in FULL:
            print('layer',i,'seconds',round(time.monotonic()-timer,1),flush=True)
    norm = hf.Qwen3_5RMSNorm(4096,eps=CONFIG.rms_norm_eps).to(device)
    norm.weight.copy_(load('norm.weight'))
    with safe_open(head_path,framework='pt',device='cpu') as sf:
        head = sf.get_tensor('lm_head.weight').to(device,dtype=torch.float32)
    for c in cases:
        row = compare(streams[c],ids[c],head,norm)
        print(c,row,flush=True)
        data['results'][c] = row
    data['seconds']=round(time.monotonic()-timer,2)
    (HERE/'cascade.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='cuda')
    args=p.parse_args()
    torch.set_num_threads(5)
    run(args.device)
