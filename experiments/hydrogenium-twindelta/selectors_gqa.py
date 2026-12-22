"""Causal selection with one token set per KV group. No gradients or training."""
import torch
import torch.nn.functional as F

BUDGET = 2048
# Shortlist for the end-to-end check, selected on development cases only.
FINALISTS = ('group_even', 'sparq64', 'pca64', 'kq64', 'kq128', 'kq64_mean', 'kq128_mean')


def basis(q, k, weighted):
    # Four Q heads for each KV head. Computed once on the dense prefix, per input.
    x = k[:, :BUDGET].double()
    mu = x.mean(1,keepdim=True)
    x = x - mu
    if weighted:
        q = q[:, :BUDGET].reshape(4,-1,256).double()
        cov = (q.mT @ q) / q.size(1)
        eye = torch.eye(256, device=x.device, dtype=x.dtype)
        reg = cov.diagonal(dim1=-2, dim2=-1).mean(-1)[:,None,None] * 1e-8 + 1e-14
        L = torch.linalg.cholesky(cov + reg*eye)
        x = x @ L
    _, U = torch.linalg.eigh(x.mT @ x)
    U = U.flip(-1)[..., :128]
    if weighted:
        Pk = L @ U
        Pq = torch.linalg.solve_triangular(L.mT, U, upper=True)
    else:
        Pk = Pq = U
    return mu.float(), Pq.float(), Pk.float()


def project_keys(k, b):
    mu, _, pk = b
    return (k-mu) @ pk


def approximate(name, q, k, index):
    # q [4, H, 256]. H may include multiple query positions in contiguous order.
    name = name.removesuffix('_mean')
    if name.startswith(('pca', 'kq')):
        which = 'pca' if name.startswith('pca') else 'kq'
        r = int(name[len(which):])
        pq, keys = index[which]
        return ((q @ pq[..., :r]) @ keys[:, :k.size(1), :r].mT) / 16
    if name in ('group_even','shared_even'):
        return (q[..., ::2] @ k[..., ::2].mT) / 8
    if name == 'sparq64':
        a = q.abs()
        top = a.topk(64,dim=-1).indices
        part = torch.zeros_like(q).scatter_(-1,top,q.gather(-1,top))
        scale = (part.abs().sum(-1,keepdim=True)/a.sum(-1,keepdim=True).clamp_min(1e-20)).clamp_min(1e-8).sqrt()
        return (part @ k.mT) / (16*scale)
    raise ValueError(name)


def topmask(scores):
    keep = scores.topk(BUDGET,dim=-1, sorted=False).indices
    return torch.zeros_like(scores,dtype=torch.bool).scatter_(-1,keep,True)


def blockmask(scores, block, n):
    # Truncate the lowest ranked admitted page when the last partial one is used.
    count = min(BUDGET//block+1, scores.size(-1))
    pages = scores.topk(count, dim=-1).indices
    ix = (pages[...,None]*block+torch.arange(block,device=scores.device)).flatten(1)
    ix = torch.where(ix<n,ix,n)
    ix = torch.where((ix<n).cumsum(-1)<=BUDGET,ix,n)
    return torch.zeros((scores.size(0),n+1),device=scores.device,dtype=torch.bool).scatter_(1,ix,True)[:, :n]


def blocks(q,k,b,quest=False):
    n = k.size(1)
    pad = (-n)%b
    pages = F.pad(k, (0,0,0,pad)).unflatten(1,(-1,b))
    valid = (torch.arange(n+pad, device=q.device)<n).reshape(-1,b)
    count = valid.sum(-1).float()
    if quest:
        lo = pages.masked_fill(~valid[...,None], torch.inf).amin(2)
        hi = pages.masked_fill(~valid[...,None], -torch.inf).amax(2)
        logits = (q.clamp_min(0) @ hi.mT + q.clamp_max(0) @ lo.mT)/16
    else:
        pooled = pages.sum(2)/count[:,None]
        logits = (q[..., ::2] @ pooled[..., ::2].mT)/8 + count.log()
    return logits.softmax(-1).mean(1)


def all_masks(q,k,index):
    n = k.size(1)
    masks, est = {}, {}
    pos = torch.arange(n,device=q.device).expand(4,-1)
    masks['window'] = pos >= n-BUDGET
    masks['sink'] = (pos<16) | (pos>=n-BUDGET+16)
    for name in ('group_even','sparq64','pca64','kq32','kq64','kq128'):
        prob = approximate(name,q,k,index).softmax(-1)
        masks[name] = topmask(prob.mean(1))
        if name == 'group_even':
            masks['shared_even'] = topmask(prob.mean((0,1),keepdim=False)[None]).expand(4,-1)
        if name in ('sparq64','kq64','kq128'):
            est[name+'_mean'] = (prob*masks[name][:,None]).sum(-1,keepdim=True)
        if name == 'kq64':
            # Group scores derived from token probabilities, not from a mean key.
            scores = F.pad(prob.mean(1),(0,(-n)%4)).unflatten(1,(-1,4)).sum(-1)
            masks['kq64_block4'] = blockmask(scores,4,n)
    scores = blocks(q,k,4)
    masks['group4'] = blockmask(scores,4,n)
    masks['shared4'] = blockmask(scores.mean(0,keepdim=True),4,n).expand(4,-1)
    masks['quest16'] = blockmask(blocks(q,k,16,True),16,n)
    return masks, est


def make_index(q,k,methods=('pca','kq')):
    out = {}
    for which in methods:
        b = basis(q,k,which=='kq')
        out[which] = b[1], project_keys(k,b)
    return out


def evaluate_one(q, k, v, gate, index):
    masks, estimates = all_masks(q,k,index)
    # Only the reference and the oracle see the dense probabilities for selection.
    p = ((q @ k.mT) / 16).softmax(-1)
    masks['oracle'] = topmask(p.mean(1))
    mask = torch.stack(list(masks.values()))
    scores = (p[None]*mask[:,:,None])
    mass = scores.sum(-1,keepdim=True)
    # Renormalize by the chosen logits to avoid underflow for weak windows.
    logits = (q @ k.mT)/16
    probs = logits[None].masked_fill(~mask[:,:,None],-torch.inf).softmax(-1)
    combined = torch.cat((p[None],probs)).transpose(0,1).flatten(1,2)
    y = (combined @ v).reshape(4,-1,4,256).transpose(0,1)
    result = dict(zip(['full',*masks], y.unbind(0)))
    masses = dict(zip(masks,mass.mean((1,2,3)).unbind(0)))
    mean = v.mean(1,keepdim=True)
    for name, m in estimates.items():
        parent = name.removesuffix('_mean')
        result[name] = m*result[parent]+(1-m)*mean
        masses[name] = masses[parent]
    packed = (torch.stack(list(result.values()))*gate).flatten(1)
    retained = torch.stack(list(masses.values()))
    check = torch.stack(((mask.sum(-1)==BUDGET).all(), (retained<=masses['oracle']+2e-6).all()))
    assert list(result)[1:] == list(masses)
    return list(masses), packed, retained, check
