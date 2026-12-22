"""Verify aggregate calculations, input separation and suffix invariance."""
import argparse
import json
from pathlib import Path
import math
from statistics import mean

HERE=Path(__file__).resolve().parent


def read(key):
    return json.loads((HERE/(key+'.json')).read_text())


def recompute():
    config,attention,rec,mc,stats,sen,cascade=map(read,('decision','attention','recurrence','math','timing','sensitivity','cascade'))
    r=config['gated_delta_rule_split_v']
    g=config['full_gqa']
    assert [i+1 for i,name in enumerate(config['cycle']*config['repeat']) if name=='full_gqa']==g['layers']
    assert sorted(g['layers']+r['layers'])==list(range(1,33))
    assert math.prod(r['state_shape_per_layer'])*24*4==48*2**20
    assert r['num_value_groups']*r['group_width']==4096
    assert math.prod(r['gate_delta']['projection'])*24==config['text_parameter_budget']['additional']
    assert config['text_parameter_budget']['prototype']==mc['budget']['split_v_text']
    assert rec['count']==24*6*32*128
    assert rec['max_split_transfer']<2e-5 and rec['max_split_active_check']<2e-5
    assert rec['aggregate']['split_v_active']['expansion_pct']==0
    assert len(set(attention['metadata']['input_sha256'].values()))==6
    assert len(set(cascade['donor_sha256_inputs_and_target'].values()))==4
    assert set(n%16 for n in attention['metadata']['lengths'])==set(range(16))
    assert max(attention['metadata']['check'].values())<2e-5
    assert len(attention['cases'])==6
    for layers in attention['cases'].values():
        assert sorted(map(int,layers))==g['layers']
        assert all(m['boundary_rel']<2e-5 for m in layers.values())
    def aggregate(study):
        rows=list(study['results'].values())
        return {name:{'same':sum(row[name]['agree'] for row in rows),
                      'total':study['scored_per_input']*len(rows),
                      **{k:mean(row[name][k] for row in rows) for k in ('kl','top1_pct','delta_nll')}}
                for name in rows[0]}
    full=aggregate(cascade)
    winner='sparq64_mean'
    test=attention['macro']['test']['long']['l2_pct']
    assert full['split_v']['kl']<2e-5 and full['split_v']['top1_pct']==100
    speed={n:row[winner]['median_us']/row['dense']['median_us'] for n,row in stats['decode'].items()}
    passed=all(attention['per_text'][c]['long']['l2_pct'][winner]<=5 for c in ('ru_passages','en_passages'))
    for row in cascade['results'].values():
        passed &= (row[winner]['kl']<=.02 and abs(row[winner]['delta_nll'])<=.02 and row[winner]['top1_pct']>=95)
    return dict(cascade=full,sensitivity=aggregate(sen),best_sparse_by_dev=cascade['all_dev_winner'],
                l2_test_pct=test[winner],accuracy_checks=passed,
                sparse_time_over_dense=speed,faster_on_all=all(r<1 for r in speed.values()))


def causal(folder):
    import torch
    import numpy as np
    from probe import tokens, signature, LENS, CASES
    from selectors_gqa import evaluate_one, make_index
    from cascade import sparse
    torch.set_num_threads(5)
    meta=read('attention')['metadata']
    for case in CASES:
        assert signature(tokens(case)[:-1])==meta['input_sha256'][case]
    ids=[signature(tokens(c)) for c in ('ru_late','en_late')]
    assert ids==[read('cascade')['donor_sha256_inputs_and_target'][c] for c in ('ru_late','en_late')]
    # Change every future key and value in the final tile. Test an unaligned cutoff.
    n=LENS[2]
    with np.load(folder/'en_passages_20.npz',allow_pickle=False) as t:
        q0,k,v,q,gate=[torch.as_tensor(t[x]) for x in ('prefix_q','k','v','q','gate')]
    q1=torch.cat((q0,q[2,:,None].expand(-1,n-2048+59,-1)),dim=1)
    k1=k[:,:q1.size(1)].clone()
    v1=v[:,:q1.size(1)].clone()
    k1[:,n:]=100*k1[:,n:].flip(-1)
    v1[:,n:]=-100*v1[:,n:].flip(-1)
    index=make_index(q0,k[:,:n])
    names,packed,_,ok=evaluate_one(q[2].view(4,4,256),k[:,:n],v[:,:n],gate[2].view(4,4,256),index)
    assert ok.all()
    errors={}
    for name in ('sparq64','sparq64_mean','kq128_mean'):
        y=sparse(q1,k1,v1,name)
        observed=(y[:,n-1]*gate[2]).flatten()
        ref=packed[1+names.index(name)]
        e=float((observed-ref).norm()/ref.norm())
        assert e<2e-5,(name,e)
        errors[name]=e
    return errors


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path,nargs='?')
    args=p.parse_args()
    res=recompute()
    if args.folder:
        res['suffix_check_error']=causal(args.folder)
    print(json.dumps(res,indent=2,allow_nan=False))
