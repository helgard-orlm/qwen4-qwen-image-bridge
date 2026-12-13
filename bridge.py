"""One causal state stream, multiple linear heads with optional per-piece residuals."""
from pathlib import Path
import struct
import numpy as np
import torch

def stream(path, layers=(8,16,24,32,39), width=2048):
    def take(n):
        raw=f.read(n)
        if len(raw)!=n: raise ValueError('truncated states')
        return raw
    with open(path,'rb') as f:
        while header:=f.read(4):
            n,=struct.unpack('<i',header)
            if not 0<n<=16384: raise ValueError('bad sequence length')
            take(4*n)
            lens=np.frombuffer(take(4*n),'<i4')
            if min(lens)<0 or max(lens)>4096: raise ValueError('invalid token length')
            pieces=[take(int(size)) for size in lens]
            starts=[i for i,p in enumerate(pieces) if p==b'<|im_start|>']
            if len(starts)!=3: raise ValueError('expected system, user, assistant')
            start=starts[1]
            states={l:np.frombuffer(take(2*n*width),'<f2').reshape(n,width)[start:] for l in layers}
            yield pieces[start:],states

def aligned(source,target):
    if b''.join(source)!=b''.join(target): raise ValueError('source/target text differs')
    def spans(row):
        off=0
        for p in row:
            if not p: raise ValueError('empty piece')
            yield (off,off+len(p))
            off+=len(p)
    pos={s:j for j,s in enumerate(spans(target))}
    return [(i,pos[s]) for i,s in enumerate(spans(source)) if s in pos]

def collect(rows,targets,extra):
    xs=[];ys=[];tokens=[];mask=[];tails=[];groups=[]
    for k,target in enumerate(targets):
        p,s=next(rows)
        q=target['pieces']
        x=target['x'].float()
        if len(q)!=len(x) or not torch.isfinite(x).all(): raise ValueError('invalid target')
        if extra:
            if q[-extra:]!=[b'<think>',b'\n']: raise ValueError('unexpected suffix')
            tails.append(x[-extra:])
            q=q[:-extra]
        a,b=zip(*aligned(p,q))
        xs.append(torch.from_numpy(np.concatenate([s[l][list(a)] for l in (8,16,39)],1)).float())
        ys.append(x[list(b)])
        tokens.extend(p[i] for i in a)
        mask.extend(3<=j<len(q)-5 for j in b)
        groups.extend([k]*len(a))
    return (torch.cat(xs),torch.cat(ys),tokens,torch.tensor(mask),
            torch.stack(tails).mean(0) if tails else torch.empty(0,ys[0].shape[1]),torch.tensor(groups))

def fit(data,lam=.03,lex=None,normalize=False):
    x,y,t,mask,tail,_=data
    d=x.shape[1]//3
    if normalize:
        x=torch.nn.functional.normalize(x.reshape(-1,3,d),dim=2).reshape(-1,3*d)
    scale=x.var(0,unbiased=False).reshape(3,d).mean(1).sqrt().repeat_interleave(d)
    x=x/scale
    a,b=x.mean(0),y.mean(0)
    X,Y=x-a,y-b
    gram=X.T@X
    rhs=X.T@Y
    penalty=lam*gram.diag().mean()
    vocab={}
    if lex:
        # Eliminate the sparse one-hot block analytically. A rare piece gets a smaller correction.
        ids=torch.tensor([vocab.setdefault(p,len(vocab)) for p in t])
        count=torch.bincount(ids).float()[:,None]
        sums=lambda v:torch.zeros(len(vocab),v.shape[1]).index_add_(0,ids,v)
        sx,sy=sums(X),sums(Y)
        gram-=(sx/(count+lex)).T@sx
        rhs-=(sx/(count+lex)).T@sy
    gram.diagonal().add_(penalty)
    W=torch.cholesky_solve(rhs,torch.linalg.cholesky(gram))
    bias=(sy-sx@W)/(count+lex) if lex else torch.empty(0,Y.shape[1])
    return dict(W=W/scale[:,None],offset=b-a@W,bias=bias,vocab=list(vocab),tail=tail,normalize=normalize)

def predict(m,x,t):
    if len(x)!=len(t) or x.shape[1]!=len(m['W']): raise ValueError('wrong state shape')
    if m['normalize']:
        x=torch.nn.functional.normalize(x.reshape(len(x),3,-1),dim=2).flatten(1)
    out=x@m['W']+m['offset']
    if m['vocab']:
        ids={p:j for j,p in enumerate(m['vocab'])}
        for i,p in enumerate(t):
            if p in ids: out[i]+=m['bias'][ids[p]]
    return out

def condition(m,row):
    p,s=row
    x=torch.from_numpy(np.concatenate([s[l] for l in (8,16,39)],1)).float()
    return torch.cat([predict(m,x,p),m['tail']])
