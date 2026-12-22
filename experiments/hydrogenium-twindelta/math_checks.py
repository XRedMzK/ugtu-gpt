"""Small deterministic tests. All gates in these examples are specified analytically."""
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def norm_rank_one(u, a):
    """Spectral norm of I-u a^T for d>=2, including the collinear case."""
    tr = 2-2*(u@a)+(u@u)*(a@a)
    det = (1-u@a)**2
    return math.sqrt((tr+math.sqrt(max(0.,tr*tr-4*det)))/2)


def stability():
    rng = np.random.default_rng(349)
    largest=0.
    for _ in range(512):
        k=rng.normal(size=16)
        k/=np.linalg.norm(k)
        a=k*rng.random(16)
        d=rng.uniform(2/3,1.5,size=16)
        u=d*k*((a@k)/(a@(d*k)))
        A=np.eye(16)-np.outer(u,a)
        largest=max(largest,abs(norm_rank_one(u,a)-np.linalg.norm(A,2)))
        assert np.isclose(a@u,a@k)
        for beta in [0.,rng.random(),1.]:
            T=(np.eye(16)-beta*np.outer(k,k))*rng.uniform(size=(1,16))
            assert np.linalg.norm(T,2)<=1+1e-12
    assert largest<1e-10
    k=np.ones(2)/math.sqrt(2)
    a=k*np.array([.2,.8])
    m=np.array([1.5,2/3])
    u=m*k*((a@k)/(a@(m*k)))
    # Alternating oblique erases, with permitted keys and erase gates.
    def erase(k,b):
        return np.eye(2)-np.outer(k/np.linalg.norm(k),b*k/np.linalg.norm(k))
    A=erase(np.array([1.,2.]),np.array([.9,.1]))
    B=erase(np.array([2.,1.]),np.array([.1,.9]))
    rho=max(abs(np.linalg.eigvals(B@A)))
    assert rho>1
    return dict(svd_checks=512,absolute_error=largest,one_step_gdn2=norm_rank_one(k,a),
                one_step_preconditioned=norm_rank_one(u,a),common_erase_eigenvalue=1-a@k,
                two_step_spectral_radius=float(rho),alpha_099_two_step=float(.99**2*rho))


def fields():
    s=np.ones(2)
    v=np.zeros(2)
    goal=np.array([.9,.1])
    y=s*(1-np.array([.1,.9]))+v
    err=lambda y,t:float(np.mean((y-t)**2))
    assert np.allclose(y,goal)
    k=np.ones(2)/math.sqrt(2)
    x=np.array([1.,-1.])
    key_axis=x-k*((k*np.array([.2,.8]))@x)
    assert np.allclose(key_axis,[1.3,-.7])
    I=np.eye(2)
    product=(I-.8*np.outer(I[0],I[0]))@(I-.8*np.outer(I[1],I[1]))
    assert np.allclose(product,.2*I)
    # Original gate parameterization plus bounded odds multiplier for write.
    logits=np.linspace(-80,80,400)
    b=1/(1+np.exp(-logits))
    max_ratio=0.
    for delta in np.linspace(-np.log(16),np.log(16),81):
        ratio=np.exp(delta)/(1+b*np.expm1(delta))
        assert np.allclose(b*ratio,1/(1+np.exp(-logits-delta)),atol=2e-15,rtol=1e-13)
        max_ratio=max(max_ratio,float(ratio.max()))
    return dict(erase_two_fields=dict(shared_best_mse=err(np.array([.5,.5]),goal),split_mse=err(y,goal)),
                append_same_value=dict(tied_best_squared_error=(1.5-1)**2,
                                       split_independent_squared_error=(1.5-(1-.25+.75))**2),
                key_side_counterexample=dict(standard_gdn2=key_axis.tolist(),scalar_erase_best_fixed_decay=x.tolist()),
                two_keys_fixed_decay=dict(one_rank_min_frobenius=.8,delta_product_frobenius=float(np.linalg.norm(product-.2*I))),
                max_value_scale=max_ratio)


def streams():
    # Extend the earlier memory test, matching the write gain along the observed key.
    d, count, steps = 16, 128, 128
    raw = np.random.default_rng(37509).standard_normal((steps,count,d))
    H=np.array([[1.]])
    while len(H)<d:
        H=np.block([[H,H],[H,-H]])
    H/=math.sqrt(d)
    names=['tied','diagonal_normalized','symmetric_diagonal','full_inverse_normalized']
    out={}
    for task in ('uniform','anisotropic','rotated'):
        keys=raw.copy()
        if task!='uniform':
            keys[...,:4]*=4
        keys/=np.linalg.norm(keys,axis=-1,keepdims=True)
        if task=='rotated':
            keys=keys@H
        S=np.zeros((len(names),count,d,d))
        P=np.tile(np.eye(d),(count,1,1))
        a=np.zeros((count,d))
        for k in keys:
            a=.99*a+.5*k**2
            r=np.log(a+1e-6)+.2
            mk=np.exp(-math.log(1.5)*r/(1+np.abs(r)))*k
            unit=mk/np.linalg.norm(mk,axis=-1,keepdims=True)
            # P = (I + sum of all previous outer products)^(-1).
            pk=np.einsum('bij,bj->bi',P,k)
            denom=(pk*k).sum(-1,keepdims=True)
            P-=pk[:,:,None]*pk[:,None,:]/(1+denom[...,None])
            direction=np.stack((k,mk/(mk*k).sum(-1,keepdims=True),unit,pk/denom))
            reads=np.stack((k,k,unit,k))
            S*=.999
            delta=k-np.einsum('rbi,rbij->rbj',reads,S)
            S+=.5*direction[...,None]*delta[:,:,None,:]
        loss=((S-np.eye(d))**2).sum((2,3))/d
        indices=np.random.default_rng(349).integers(count,size=(4000,count))
        out[task]={}
        for name,x in zip(names,loss):
            paired=(x-loss[0])[indices].mean(1)
            out[task][name]=dict(mse=float(x.mean()),change_pct=float(100*(x.mean()/loss[0].mean()-1)),
                                  wins=int((x<loss[0]).sum()),bootstrap95_delta=np.quantile(paired,[.025,.975]).tolist())
    for name in ('tied','full_inverse_normalized'):
        assert abs(out['rotated'][name]['mse']-out['anisotropic'][name]['mse'])<1e-13
    return dict(d=d,streams=count,steps=steps,cases=out)


def budget():
    total=8_953_803_264
    return dict(text_donor=total,split_v_new_per_layer=96*4096,split_v_text=total+24*96*4096,
                split_v_state_mib_24_fp32=24*64*128*64*4/2**20,
                original_state_mib_24_fp32=24*32*128*128*4/2**20,
                full_gqa_kv_gib_131072_bf16=8*2*4*256*131072*2/2**30)


if __name__=='__main__':
    data=dict(stability=stability(),edits=fields(),streams=streams(),budget=budget())
    print(json.dumps(data,indent=2,allow_nan=False))
