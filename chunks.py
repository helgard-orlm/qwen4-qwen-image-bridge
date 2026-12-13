"""the bridge.py fit (normalize rows, per-layer scale, ridge + per-piece lexical residual) from per-chunk SUMS.
Same math as bridge.fit on the union of chunks, but each chunk is reduced once to its sums and chunks are just added.
  python chunks.py build NAME Q4_BIN Q3_PT      -> $STATS_DIR/NAME.pt  (default ./stats)
  python chunks.py fit OUT.pt NAME [NAME*W ...]  -> adapter usable by bridge.predict / condition (W = chunk weight)
  python chunks.py merge NAME NAME [NAME ...]     -> one summed chunk $STATS_DIR/NAME.pt (first name = output)"""
import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bridge import stream, collect
S = os.environ.get('STATS_DIR', 'stats'); os.makedirs(S, exist_ok=True)
def build(name, q4, q3):
    x, y, t, *_ = collect(stream(q4), torch.load(q3, weights_only=False, map_location='cpu'), 0)
    d = x.shape[1] // 3
    x = torch.nn.functional.normalize(x.reshape(-1, 3, d), dim=2).reshape(-1, 3 * d)
    st = {'n': len(x), 'sx': x.double().sum(0), 'sxx': torch.zeros(3 * d, 3 * d, dtype=torch.float64),
          'sy': y.double().sum(0), 'sxy': torch.zeros(3 * d, y.shape[1], dtype=torch.float64)}
    for i in range(0, len(x), 8192):
        xb, yb = x[i:i + 8192].double(), y[i:i + 8192].double()
        st['sxx'] += xb.T @ xb; st['sxy'] += xb.T @ yb
    vocab = {}
    ids = torch.tensor([vocab.setdefault(p, len(vocab)) for p in t])
    st['vocab'] = list(vocab); st['cnt'] = torch.bincount(ids, minlength=len(vocab)).double()
    st['psx'] = torch.zeros(len(vocab), 3 * d).index_add_(0, ids, x)          # float32 per-piece sums
    st['psy'] = torch.zeros(len(vocab), y.shape[1]).index_add_(0, ids, y)
    torch.save(st, f'{S}/{name}.pt'); print('built', name, 'rows', len(x), 'pieces', len(vocab))
def load_sum(names):
    tot = None
    for spec in names:                                   # NAME or NAME*W (weight = how many times the chunk counts)
        nm, w = (spec.split('*') + ['1'])[:2]; w = float(w)
        s = torch.load(f'{S}/{nm}.pt', weights_only=False)
        for k in ('n', 'sx', 'sxx', 'sy', 'sxy', 'cnt', 'psx', 'psy'): s[k] = s[k] * w
        if tot is None: tot = {k: s[k] for k in ('n', 'sx', 'sxx', 'sy', 'sxy')}; voc = {}; cnt, psx, psy = [], [], []
        else:
            for k in ('n', 'sx', 'sxx', 'sy', 'sxy'): tot[k] = tot[k] + s[k]
        for j, p in enumerate(s['vocab']):
            if p not in voc: voc[p] = len(voc); cnt.append(0.); psx.append(torch.zeros(s['psx'].shape[1], dtype=torch.float64)); psy.append(torch.zeros(s['psy'].shape[1], dtype=torch.float64))
            k = voc[p]; cnt[k] += float(s['cnt'][j]); psx[k] += s['psx'][j].double(); psy[k] += s['psy'][j].double()
        del s
    return tot, list(voc), torch.tensor(cnt, dtype=torch.float64)[:, None], torch.stack(psx), torch.stack(psy)
def fit(names, lam=.1, lex=2):
    tot, vocab, cnt, psx, psy = load_sum(names)
    n = tot['n']; a = tot['sx'] / n; b = tot['sy'] / n
    d3 = len(a); d = d3 // 3
    var = tot['sxx'].diagonal() / n - a * a
    scale = var.reshape(3, d).mean(1).sqrt().repeat_interleave(d)
    gram = (tot['sxx'] - n * torch.outer(a, a)) / torch.outer(scale, scale)
    rhs = (tot['sxy'] - n * torch.outer(a, b)) / scale[:, None]
    penalty = lam * gram.diagonal().mean()
    sx = (psx - cnt * a) / scale; sy = psy - cnt * b                      # centred, scaled per-piece sums
    gram -= (sx / (cnt + lex)).T @ sx; rhs -= (sx / (cnt + lex)).T @ sy
    gram.diagonal().add_(penalty)
    W = torch.cholesky_solve(rhs, torch.linalg.cholesky(gram))
    bias = (sy - sx @ W) / (cnt + lex)
    W = W / scale[:, None]
    return dict(W=W.float(), offset=(b - a @ W).float(), bias=bias.float(), vocab=vocab,
                tail=torch.empty(0, len(b)), normalize=True)
def merge(out, names):
    tot, vocab, cnt, psx, psy = load_sum(names)
    tot.update(vocab=vocab, cnt=cnt[:, 0], psx=psx.float(), psy=psy.float())
    torch.save(tot, f'{S}/{out}.pt'); print('merged', names, '->', out, 'rows', tot['n'], 'pieces', len(vocab))
if __name__ == '__main__':
    if sys.argv[1] == 'build': build(*sys.argv[2:5])
    elif sys.argv[1] == 'merge': merge(sys.argv[2], sys.argv[3:])
    else: torch.save(fit(sys.argv[3:]), sys.argv[2]); print('saved', sys.argv[2])
