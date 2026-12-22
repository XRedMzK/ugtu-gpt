"""Compare GQA outputs after the original sigmoid gate and output projection."""
import argparse
import json
import time

import torch
import numpy as np
from probe import Path, HERE, CASES, FULL, LENS, DEV, TEST, load
from selectors_gqa import FINALISTS, make_index, evaluate_one


def single(path, proj):
    with np.load(path,allow_pickle=False) as t:
        q, k, v, gate, q0 = [torch.as_tensor(t[x],device=proj.device) for x in ('q','k','v','gate','prefix_q')]
    index = make_index(q0,k)
    out, mass, checks = [], [], []
    for j,n in enumerate(LENS):
        names, y, keep, ok = evaluate_one(q[j].reshape(4,4,256),k[:, :n],v[:, :n],gate[j].view(4,4,256),index)
        out.append(y)
        mass.append(keep)
        checks.append(ok)
    assert torch.stack(checks).all()
    y = torch.nn.functional.linear(torch.stack(out), proj)
    error = (y[:,1:]-y[:,:1]).double().square().sum(-1)
    ref = y[:,0].double().square().sum(-1)
    masses = torch.stack(mass)
    assert float((error[0].max()/ref[0]).sqrt()) < 2e-5
    assert (masses[0]-1).abs().max() < 2e-6
    def unpack(x):
        return dict(zip(names,x.tolist()))
    def section(start):
        ix = torch.tensor([n>=start for n in LENS], device=proj.device)
        return dict(l2_pct=unpack(100*(error[ix].sum(0)/ref[ix].sum()).sqrt()),
                    mass_pct=unpack(100*masses[ix].mean(0)))
    return dict(all=section(2049),long=section(6144),boundary_rel=float((error[0].max()/ref[0]).sqrt()))


def average(rows):
    return {s:{key:{name:float(np.mean([r[s][key][name] for r in rows]))
                   for name in rows[0][s][key]} for key in ('l2_pct','mass_pct')} for s in ('all','long')}


@torch.inference_mode()
def main(folder,device):
    start = time.monotonic()
    report = dict(metadata=json.loads((folder/'meta.json').read_text()),cases={},macro={})
    for subset,cases in [('dev',DEV),('test',TEST)]:
        for i in FULL:
            proj = load(f'layers.{i-1}.self_attn.o_proj.weight').to(device)
            for c in cases:
                report['cases'].setdefault(c,{})[i] = single(folder/f'{c}_{i}.npz',proj)
            print(subset,i,round(time.monotonic()-start,1),flush=True)
        agg = average([result for c in cases for result in report['cases'][c].values()])
        report['macro'][subset] = agg
        if subset=='dev':
            report['selected'] = min(FINALISTS,key=agg['long']['l2_pct'].get)
            print('locked',report['selected'])
        print(subset,agg['long']['l2_pct'],flush=True)
    report['per_text']={c:average(list(report['cases'][c].values())) for c in CASES}
    report['per_layer_test']={i:average([report['cases'][c][i] for c in TEST]) for i in FULL}
    report['seconds'] = round(time.monotonic()-start,2)
    (HERE/'attention.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--device',default='cuda')
    args = p.parse_args()
    torch.set_num_threads(5)
    main(args.folder,args.device)
