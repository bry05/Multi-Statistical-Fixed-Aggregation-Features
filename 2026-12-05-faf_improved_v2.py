"""
2026-12-05-faf_improved_v2.py  -  Group 12, EECS 4740/5740 Final Project (ONE FILE, all code)
Reproduction of "Fixed Aggregation Features Can Rival GNNs" (Rubio-Madrigal & Burkholz, ICML 2026),
our extension MS-FAF, and the improved code: faster GPU training, faster features, MS-FAF v2 (FAF4 + std),
and k-hop RING statistics (idea from our teammate's faf_experiments2.py, rewritten with sparse matrices).

Usage (python 2026-12-05-faf_improved_v2.py <stages>):
  Original reproduction (results/):   prep | main,ablation,hops
  Improved code (results_v2/):        check | speed | tune | report | feattime | analyze
    check    : fast feature builder (and sparse rings) give the same features as the originals
    speed    : 5 main methods, original vs faster code, same GPU, paper hyperparameters
    tune     : FAF4 / MS-FAF / MS-FAF v2 / v2+degree / v2+ring2 / v2+ring2,3, same 24-setting grid,
               chosen by VALIDATION only
    report   : best setting per candidate (report.txt, best.json)
    feattime : fair feature-build timing (warm-up, median of 7) -> feattime.json
    analyze  : speed table, tuned results, Welch t-tests -> analysis_v2.json
    demo     : narrated live run on Chameleon (used for the presentation video)
Env vars: DATASETS (default cora,citeseer,chameleon), RESULTS_DIR, AMP=0 to disable bf16, CANDS="name|name",
          SCALES="0" or "1" (run half of the tuning grid),
          METHODS, ABLATION_RUNS (original stages).
Saves every finished run to <RESULTS_DIR>/results.jsonl; finished runs are skipped on restart.
"""

import os, sys
_V2_STAGES = {"check", "speed", "tune", "report", "feattime", "analyze", "demo"}
if len(sys.argv) > 1 and set(sys.argv[1].split(",")) & _V2_STAGES:
    os.environ.setdefault("RESULTS_DIR", "results_v2")
import json, time, math, random, subprocess, importlib, urllib.request, platform

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, os.environ.get("RESULTS_DIR", "results"))
os.makedirs(DATA, exist_ok=True)
os.makedirs(OUT, exist_ok=True)  # RESULTS_DIR may be nested, e.g. parts/cora__GCN
LOG = open(os.path.join(OUT, "run_log.txt"), "a", encoding="utf-8")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


# ---------------------------------------------------------------- 0. packages
def ensure(pkg, pip_name=None):
    try:
        importlib.import_module(pkg)
    except ImportError:
        log(f"Installing {pip_name or pkg} ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", pip_name or pkg])


for p, pn in [("numpy", None), ("torch", None), ("torch_geometric", "torch_geometric"), ("sklearn", "scikit-learn")]:
    ensure(p, pn)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv, GATConv
from sklearn.metrics import f1_score
from torch_geometric.utils import to_undirected, remove_self_loops, add_self_loops, degree, scatter

torch.set_num_threads(int(os.environ.get("THREADS", 0)) or max(1, os.cpu_count() or 1))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sync():                          # make GPU timings honest
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


def fix_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------- 1. data
CHAMELEON_URL = "https://github.com/yandex-research/heterophilous-graphs/raw/main/data/chameleon_filtered.npz"


def class_rand_splits(label, per_class=20, valid_num=500, test_num=1000):
    """Same as data_utils.class_rand_splits in the official code."""
    train_idx, non_train = [], []
    idx = torch.arange(label.shape[0])
    for c in label.unique():
        idx_c = idx[label == c]
        perm = idx_c[torch.randperm(idx_c.shape[0])]
        train_idx += perm[:per_class].tolist()
        non_train += perm[per_class:].tolist()
    non_train = torch.as_tensor(non_train)
    non_train = non_train[torch.randperm(non_train.shape[0])]
    return {"train": torch.as_tensor(train_idx), "valid": non_train[:valid_num],
            "test": non_train[valid_num:valid_num + test_num]}


def load(name):
    if name in ("cora", "citeseer"):
        ds = Planetoid(os.path.join(DATA, "Planetoid"), name.capitalize() if name == "cora" else "CiteSeer")
        d = ds[0]
        x, y, ei = d.x.float(), d.y.long(), d.edge_index
        fix_seed(123)                       # official: fix_seed(args.seed=123) before the split
        splits = [class_rand_splits(y)]     # one split, reused by all 5 runs
    else:
        path = os.path.join(DATA, "chameleon_filtered.npz")
        if not os.path.exists(path):
            log("Downloading", CHAMELEON_URL)
            urllib.request.urlretrieve(CHAMELEON_URL, path)
        z = np.load(path)
        x = torch.as_tensor(z["node_features"]).float()
        y = torch.as_tensor(z["node_labels"]).long()
        ei = torch.as_tensor(z["edges"]).T.long()
        n_idx = np.arange(x.shape[0])
        splits = [{"train": torch.as_tensor(n_idx[z["train_masks"][i]]),
                   "valid": torch.as_tensor(n_idx[z["val_masks"][i]]),
                   "test": torch.as_tensor(n_idx[z["test_masks"][i]])} for i in range(10)]
    n = x.shape[0]
    ei = to_undirected(ei)
    ei, _ = remove_self_loops(ei)
    ei, _ = add_self_loops(ei, num_nodes=n)
    return x, y, ei, splits


# ---------------------------------------------------------------- 2. fixed aggregation (as aggregation.py)
@torch.no_grad()
def norm_mean_step(h, ei):          # symmetric-normalised mean:  D^-1/2 (A+I) D^-1/2 h
    src, dst = ei
    deg = degree(src, h.size(0), dtype=h.dtype).clamp(min=1)
    w = (deg[src] * deg[dst]).sqrt().reciprocal()
    return scatter(h[src] * w.unsqueeze(-1), dst, dim=0, dim_size=h.size(0), reduce="sum")


@torch.no_grad()
def reduce_step(h, ei, r):          # sum / max / min over the closed neighbourhood
    src, dst = ei
    return scatter(h[src], dst, dim=0, dim_size=h.size(0), reduce=r)


@torch.no_grad()
def std_step(h, ei):                # population std of the neighbour values
    src, dst = ei
    m = scatter(h[src], dst, dim=0, dim_size=h.size(0), reduce="mean")
    m2 = scatter(h[src] ** 2, dst, dim=0, dim_size=h.size(0), reduce="mean")
    return (m2 - m ** 2).clamp(min=0).sqrt()


STEP = {"mean": norm_mean_step,
        "sum": lambda h, ei: reduce_step(h, ei, "sum"),
        "max": lambda h, ei: reduce_step(h, ei, "max"),
        "min": lambda h, ei: reduce_step(h, ei, "min"),
        "std": std_step}


@torch.no_grad()
def build_features(x, ei, reducers, K, add_degree=False):
    """z_v = x_v (+) [h_v^(k,r) for r in reducers, k = 1..K] (+) [deg_v, log(1+deg_v)]   (Eq. 1-2 of the paper)"""
    feats = [x]
    for r in reducers:
        cur = x
        for _ in range(K):
            cur = STEP[r](cur, ei)
            feats.append(cur)
    if add_degree:
        deg = degree(ei[1], x.size(0), dtype=x.dtype)          # closed-neighbourhood degree
        feats.append(torch.stack([deg, torch.log1p(deg)], 1))
    return torch.cat(feats, 1)


# ---------------------------------------------------------------- 3. models (as model_faf.py / model.py)
class FAFMLP(nn.Module):
    def __init__(self, d, hidden, c, layers=2, dropout=0.0, ln=False, bn=False):
        super().__init__()
        self.dropout = dropout
        self.inorm = nn.LayerNorm(d) if ln else (nn.BatchNorm1d(d) if bn else None)
        dims = [d] + [hidden] * (layers - 1) + [c]
        self.lins = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.norms = nn.ModuleList((nn.LayerNorm(hidden) if ln else nn.BatchNorm1d(hidden))
                                   for _ in range(layers - 1)) if (ln or bn) else nn.ModuleList()
        self.reset_parameters()

    def reset_parameters(self):
        for l in self.lins:
            nn.init.xavier_uniform_(l.weight); nn.init.zeros_(l.bias)
        if self.inorm is not None:
            self.inorm.reset_parameters()
        for m in self.norms:
            m.reset_parameters()

    def forward(self, h, ei=None):
        if self.inorm is not None:
            h = self.inorm(h)
        for i, lin in enumerate(self.lins[:-1]):
            h = F.dropout(h, self.dropout, self.training)
            h = lin(h)
            if len(self.norms):
                h = self.norms[i](h)
            h = F.relu(h)
        h = F.dropout(h, self.dropout, self.training)
        return self.lins[-1](h)


class MPNN(nn.Module):
    def __init__(self, d, hidden, c, layers, dropout, gnn="gcn", res=False, ln=False, bn=False):
        super().__init__()
        self.dropout, self.res, self.ln, self.bn = dropout, res, ln, bn
        self.convs, self.lins, self.lns, self.bns = nn.ModuleList(), nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for i in range(layers):
            a = d if i == 0 else hidden
            self.convs.append(GATConv(a, hidden, heads=1, concat=True, add_self_loops=False, bias=False)
                              if gnn == "gat" else GCNConv(a, hidden, cached=False, normalize=True))
            self.lins.append(nn.Linear(a, hidden))
            self.lns.append(nn.LayerNorm(hidden))
            self.bns.append(nn.BatchNorm1d(hidden))
        self.out = nn.Linear(hidden, c)

    def reset_parameters(self):
        for m in list(self.convs) + list(self.lins) + list(self.lns) + list(self.bns) + [self.out]:
            m.reset_parameters()

    def forward(self, x, ei):
        for i, conv in enumerate(self.convs):
            x = conv(x, ei) + self.lins[i](x) if self.res else conv(x, ei)
            if self.ln:
                x = self.lns[i](x)
            elif self.bn:
                x = self.bns[i](x)
            x = F.dropout(F.relu(x), self.dropout, self.training)
        return self.out(x)


# ---------------------------------------------------------------- 4. hyperparameters (best_hyperparams.json)
HP = {
    "cora": {"epochs": 500, "runs": 5,
             "gcn": dict(hidden=512, lr=0.001, layers=3, wd=5e-4, dropout=0.7),
             "gat": dict(hidden=512, lr=0.001, layers=3, wd=5e-4, dropout=0.2, res=True),
             "faf": dict(hidden=512, lr=0.01, K=3, mlp_layers=3, wd=0.01, dropout=0.7, ln=True)},
    "citeseer": {"epochs": 500, "runs": 5,
                 "gcn": dict(hidden=512, lr=0.001, layers=2, wd=0.01, dropout=0.5),
                 "gat": dict(hidden=256, lr=0.001, layers=3, wd=0.01, dropout=0.5, res=True),
                 "faf": dict(hidden=512, lr=0.01, K=2, mlp_layers=5, wd=0.01, dropout=0.3)},
    "chameleon": {"epochs": 200, "runs": 10,
                  "gcn": dict(hidden=512, lr=0.005, layers=5, wd=0.001, dropout=0.2),
                  "gat": dict(hidden=256, lr=0.01, layers=2, wd=0.001, dropout=0.7, bn=True, res=True),
                  "faf": dict(hidden=512, lr=0.001, K=5, mlp_layers=5, wd=0.01, dropout=0.3, bn=True)},
}

FAF4 = ["mean", "sum", "max", "min"]          # paper's main variant (multi_agg)
MSFAF = ["mean", "max", "min", "std"]          # our extension (+ degree features)

# name -> (reducers, add_degree, K override or None, stage)
VARIANTS = {
    "MLP (no graph)":      ([], False, 0, "main"),
    "FAF4 (paper)":        (FAF4, False, None, "main"),
    "MS-FAF (ours)":       (MSFAF, True, None, "main"),
    # ablation: single reducers and leave-one-out from MS-FAF
    "mean only":           (["mean"], False, None, "ablation"),
    "sum only":            (["sum"], False, None, "ablation"),
    "max only":            (["max"], False, None, "ablation"),
    "min only":            (["min"], False, None, "ablation"),
    "std only":            (["std"], False, None, "ablation"),
    "FAF4 + std":          (FAF4 + ["std"], False, None, "ablation"),
    "FAF4 + degree":       (FAF4, True, None, "ablation"),
    "MS-FAF - std":        (["mean", "max", "min"], True, None, "ablation"),
    "MS-FAF - degree":     (MSFAF, False, None, "ablation"),
    "MS-FAF - max/min":    (["mean", "std"], True, None, "ablation"),
    # hop ablation for MS-FAF
    "MS-FAF K=1":          (MSFAF, True, 1, "hops"),
    "MS-FAF K=2":          (MSFAF, True, 2, "hops"),
    "MS-FAF K=3":          (MSFAF, True, 3, "hops"),
}
ABLATION_RUNS = int(os.environ.get("ABLATION_RUNS", "3"))   # 3 on a laptop CPU; set to 10 on the OSC GPU


# ---------------------------------------------------------------- 5. training loop (as main.py)
def run_one(model, inp, ei, y, split, lr, wd, epochs, use_graph):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    tr, va, te = (split[k].to(DEVICE) for k in ("train", "valid", "test"))
    best_val, best_test, best_ep, best_f1 = -1.0, 0.0, 0, 0.0
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    sync()
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        out = model(inp, ei) if use_graph else model(inp)
        loss = F.nll_loss(F.log_softmax(out[tr], 1), y[tr])
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            pred = (model(inp, ei) if use_graph else model(inp)).argmax(1)
        v = (pred[va] == y[va]).float().mean().item()
        if v > best_val:
            best_val, best_test, best_ep = v, (pred[te] == y[te]).float().mean().item(), ep
            best_f1 = f1_score(y[te].cpu().numpy(), pred[te].cpu().numpy(), average="macro")
    sync()
    train_s = time.perf_counter() - t0
    model.eval()
    t1 = time.perf_counter()
    with torch.no_grad():
        for _ in range(5):
            model(inp, ei) if use_graph else model(inp)
    sync()
    infer_ms = (time.perf_counter() - t1) / 5 * 1000
    mem_mb = torch.cuda.max_memory_allocated() / 2**20 if DEVICE.type == "cuda" else float("nan")
    return dict(val=best_val, test=best_test, f1=best_f1, best_epoch=best_ep, train_s=train_s,
                infer_ms=infer_ms, mem_mb=mem_mb)


def done_keys():
    p = os.path.join(OUT, "results.jsonl")
    if not os.path.exists(p):
        return set()
    return {(r["dataset"], r["method"], r["run"]) for r in map(json.loads, open(p, encoding="utf-8"))}


def save(rec):
    with open(os.path.join(OUT, "results.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def experiment(ds, method, stages):
    x, y, ei, splits = load(ds)
    x, y, ei = x.to(DEVICE), y.to(DEVICE), ei.to(DEVICE)
    hp, c = HP[ds], int(y.max()) + 1
    finished = done_keys()
    for name in method:
        if name in ("GCN", "GAT"):
            stage, cfg = "main", hp[name.lower()]
        else:
            reducers, add_deg, k_over, stage = VARIANTS[name]
            cfg = hp["faf"]
        if stage not in stages:
            continue
        runs = hp["runs"] if stage == "main" else min(ABLATION_RUNS, hp["runs"])
        todo = [r for r in range(runs) if (ds, name, r) not in finished]
        if not todo:
            continue
        feat_s, d_in = 0.0, x.shape[1]
        if name in ("GCN", "GAT"):
            inp, use_graph = x, True
        else:
            K = cfg["K"] if k_over is None else k_over
            sync()
            t0 = time.perf_counter()
            inp = build_features(x, ei, reducers, K, add_deg)
            sync()
            feat_s = time.perf_counter() - t0
            inp = inp.contiguous()
            d_in, use_graph = inp.shape[1], False
        log(f"\n=== {ds} | {name} | input dim {d_in} | runs {todo} ===")
        fix_seed(123)
        for r in range(runs):
            split = splits[0] if len(splits) == 1 else splits[r]
            if name in ("GCN", "GAT"):
                model = MPNN(x.shape[1], cfg["hidden"], c, cfg["layers"], cfg["dropout"], name.lower(),
                             cfg.get("res", False), cfg.get("ln", False), cfg.get("bn", False)).to(DEVICE)
            else:
                model = FAFMLP(d_in, cfg["hidden"], c, cfg["mlp_layers"], cfg["dropout"],
                               cfg.get("ln", False), cfg.get("bn", False)).to(DEVICE)
            model.reset_parameters()
            if r not in todo:                      # already finished in an earlier session
                continue
            res = run_one(model, inp, ei, y, split, cfg["lr"], cfg["wd"], hp["epochs"], use_graph)
            res.update(dataset=ds, method=name, run=r, stage=stage, input_dim=d_in, feat_s=feat_s,
                       params=sum(p.numel() for p in model.parameters()),
                       device=str(DEVICE), torch=torch.__version__)
            save(res)
            log(f"  run {r}: test {100*res['test']:.2f}%  val {100*res['val']:.2f}%  "
                f"F1 {100*res['f1']:.2f}  epoch {res['best_epoch']}  train {res['train_s']:.1f}s  params {res['params']:,}")


def summary():
    p = os.path.join(OUT, "results.jsonl")
    rows = {}
    for r in map(json.loads, open(p, encoding="utf-8")):
        rows.setdefault((r["dataset"], r["method"]), []).append(r)
    lines = ["dataset,method,stage,runs,test_mean,test_std,f1_mean,f1_std,val_mean,input_dim,params,feat_s,train_s_per_run,infer_ms,peak_mem_mb"]
    for (ds, m), rs in sorted(rows.items()):
        t = np.array([r["test"] for r in rs]) * 100
        v = np.array([r["val"] for r in rs]) * 100
        f = np.array([r.get("f1", np.nan) for r in rs]) * 100
        lines.append(f"{ds},{m},{rs[0]['stage']},{len(rs)},{t.mean():.2f},{t.std():.2f},{f.mean():.2f},{f.std():.2f},"
                     f"{v.mean():.2f},{rs[0]['input_dim']},{rs[0]['params']},{rs[0]['feat_s']:.3f},"
                     f"{np.mean([r['train_s'] for r in rs]):.2f},{np.mean([r['infer_ms'] for r in rs]):.2f},"
                     f"{np.mean([r.get('mem_mb', np.nan) for r in rs]):.1f}")
    open(os.path.join(OUT, "summary.csv"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    log("\n" + "\n".join(lines))


# ================================================================ IMPROVED CODE (v2)
import itertools

AMP = os.environ.get("AMP", "1") == "1" and DEVICE.type == "cuda"


# ---------------------------------------------------------------- 1. fast fixed aggregation
@torch.no_grad()
def sparse_ops(ei, n):
    """Build the aggregation matrices once per graph (row = destination node)."""
    src, dst = ei
    idx = torch.stack([dst, src])
    deg = degree(src, n).clamp(min=1)                       # same normalisation as norm_mean_step
    w_sym = (deg[src] * deg[dst]).sqrt().reciprocal()
    cnt = degree(dst, n).clamp(min=1)                       # neighbours per node, for plain means
    mk = lambda w: torch.sparse_coo_tensor(idx, w, (n, n)).coalesce().to_sparse_csr()
    return {"sym": mk(w_sym), "sum": mk(torch.ones_like(w_sym)), "avg": mk(1.0 / cnt[dst]), "ei": ei, "n": n}


@torch.no_grad()
def fast_step(h, ops, r):
    if r == "mean":
        return ops["sym"] @ h
    if r == "sum":
        return ops["sum"] @ h
    if r == "std":                                          # one pass for E[h], one for E[h^2]
        m, m2 = ops["avg"] @ h, ops["avg"] @ (h * h)
        return (m2 - m * m).clamp(min=0).sqrt()
    src, dst = ops["ei"]                                    # max / min: no sparse equivalent
    return scatter(h[src], dst, dim=0, dim_size=ops["n"], reduce=r)


# ---------------------------------------------------------------- 1b. k-hop RING statistics
# Idea from our teammate's faf_experiments2.py: the iterated features nest the reducer (max of max of ...);
# a ring statistic is taken directly over the nodes at shortest-path distance EXACTLY k from v.
# His version builds a dense n x n matrix (O(n^2) memory, O(n^3) time); this one is sparse (O(edges)).
@torch.no_grad()
def khop_rings_dense(ei, n, hops):
    """Teammate's original dense version, kept ONLY as the reference for stage "check"."""
    A = torch.zeros(n, n, device=ei.device)
    A[ei[1], ei[0]] = 1.0
    prev, cur, rings = A > 0, A, {}
    for k in range(2, max(hops) + 1):
        cur = ((cur @ A) > 0).float()
        reach = cur > 0
        if k in hops:
            dst, src = (reach & ~prev).nonzero(as_tuple=True)
            rings[k] = torch.stack([src, dst])
        prev = reach
    return rings


@torch.no_grad()
def sparse_rings(ei, n, hops):
    """{k: edge_index (src, dst)}: src is at shortest-path distance exactly k from dst. ei has self-loops,
    so the pattern of A^k = 'reachable within k hops'; ring k = pattern(A^k) minus pattern(A^(k-1))."""
    ones = lambda m: torch.sparse_coo_tensor(m.indices(), torch.ones_like(m.values()), (n, n)).coalesce()
    A = ones(torch.sparse_coo_tensor(torch.stack([ei[1], ei[0]]),
                                     torch.ones(ei.size(1), device=ei.device), (n, n)).coalesce())
    key = lambda m: m.indices()[0] * n + m.indices()[1]
    prev, rings = A, {}
    for k in range(2, max(hops) + 1):
        cur = ones(torch.sparse.mm(prev, A).coalesce())
        if k in hops:
            new = ~torch.isin(key(cur), key(prev))
            dst, src = cur.indices()[:, new]
            rings[k] = torch.stack([src, dst])
        prev = cur
    return rings


@torch.no_grad()
def ring_stats_ref(x, rei, reducers, chunk=256):
    """Teammate's scatter version (reference for stage "check")."""
    src, dst, n = rei[0], rei[1], x.size(0)
    out = []
    for r in reducers:
        cols = []
        for j in range(0, x.size(1), chunk):
            xs = x[:, j:j + chunk]
            if r == "std":
                m = scatter(xs[src], dst, dim=0, dim_size=n, reduce="mean")
                m2 = scatter(xs[src] ** 2, dst, dim=0, dim_size=n, reduce="mean")
                cols.append((m2 - m ** 2).clamp(min=0).sqrt())
            else:
                cols.append(scatter(xs[src], dst, dim=0, dim_size=n, reduce=r))
        out.append(torch.cat(cols, 1))
    return out


@torch.no_grad()
def ring_stats_fast(x, rei, reducers, chunk=256):
    """Same statistics; mean / sum / std as sparse-matrix products, max / min by chunked scatter.
    'mean' over a ring is the plain mean (not symmetric-normalised); empty rings give 0."""
    src, dst, n = rei[0], rei[1], x.size(0)
    idx = torch.stack([dst, src])
    cnt = degree(dst, n).clamp(min=1)
    S = torch.sparse_coo_tensor(idx, torch.ones(src.numel(), device=x.device), (n, n)).coalesce().to_sparse_csr()
    M = torch.sparse_coo_tensor(idx, 1.0 / cnt[dst], (n, n)).coalesce().to_sparse_csr()
    out = []
    for r in reducers:
        if r == "mean":
            out.append(M @ x)
        elif r == "sum":
            out.append(S @ x)
        elif r == "std":
            m, m2 = M @ x, M @ (x * x)
            out.append((m2 - m * m).clamp(min=0).sqrt())
        else:
            out.append(torch.cat([scatter(x[src, j:j + chunk], dst, dim=0, dim_size=n, reduce=r)
                                  for j in range(0, x.size(1), chunk)], 1))
    return out


@torch.no_grad()
def build_fast(x, ops, reducers, K, add_degree=False, rings=None, ring_hops=()):
    feats = [x]
    for k in ring_hops:                                     # same column order as the teammate's version
        feats += ring_stats_fast(x, rings[k], reducers)
    for r in reducers:
        cur = x
        for _ in range(K):
            cur = fast_step(cur, ops, r)
            feats.append(cur)
    if add_degree:
        deg = degree(ops["ei"][1], x.size(0), dtype=x.dtype)
        feats.append(torch.stack([deg, torch.log1p(deg)], 1))
    return torch.cat(feats, 1).contiguous()


# ---------------------------------------------------------------- 2. fast training loop (same protocol)
def run_fast(model, inp, ei, y, split, lr, wd, epochs, use_graph, amp=AMP):
    """Same as faf_experiments.run_one (Adam, full batch, test acc at the first best-validation epoch),
    but the bookkeeping stays on the GPU (no .item() or sklearn call inside the loop) and the forward
    pass runs in bf16 autocast. Macro-F1 is computed once, from the predictions of the chosen epoch."""
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    tr, va, te = (split[k].to(DEVICE) for k in ("train", "valid", "test"))
    fwd = (lambda: model(inp, ei)) if use_graph else (lambda: model(inp))
    best_val = torch.tensor(-1.0, device=DEVICE)
    best_test = torch.tensor(0.0, device=DEVICE)
    best_ep = torch.tensor(0, device=DEVICE)
    best_pred = torch.zeros_like(y)
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    sync()
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.bfloat16, enabled=amp):
            out = fwd()
        loss = F.cross_entropy(out[tr].float(), y[tr])      # = nll_loss(log_softmax) of the original
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad(), torch.autocast(device_type=DEVICE.type, dtype=torch.bfloat16, enabled=amp):
            pred = fwd().argmax(1)
        v = (pred[va] == y[va]).float().mean()
        better = v > best_val                               # strict ">" keeps the FIRST best epoch
        best_val = torch.where(better, v, best_val)
        best_test = torch.where(better, (pred[te] == y[te]).float().mean(), best_test)
        best_ep = torch.where(better, torch.tensor(ep, device=DEVICE), best_ep)
        best_pred = torch.where(better, pred, best_pred)
    sync()
    train_s = time.perf_counter() - t0
    model.eval()
    t1 = time.perf_counter()
    with torch.no_grad(), torch.autocast(device_type=DEVICE.type, dtype=torch.bfloat16, enabled=amp):
        for _ in range(5):
            fwd()
    sync()
    infer_ms = (time.perf_counter() - t1) / 5 * 1000
    mem_mb = torch.cuda.max_memory_allocated() / 2**20 if DEVICE.type == "cuda" else float("nan")
    f1 = f1_score(y[te].cpu().numpy(), best_pred[te].cpu().numpy(), average="macro")
    return dict(val=best_val.item(), test=best_test.item(), f1=f1, best_epoch=int(best_ep.item()),
                train_s=train_s, infer_ms=infer_ms, mem_mb=mem_mb)


# ---------------------------------------------------------------- 3. candidates and grid
# name -> (reducers, add_degree[, ring_hops])
CANDIDATES = {
    "FAF4 (retuned)":      (FAF4, False),                 # control: the paper's method, same tuning budget
    "MS-FAF (retuned)":    (MSFAF, True),                 # our original extension, now tuned for itself
    "MS-FAF v2":           (FAF4 + ["std"], False),       # keep sum, add spread (what the ablation pointed to)
    "MS-FAF v2 + degree":  (FAF4 + ["std"], True),        # v2 plus the degree columns
    "v2 + ring2":          (FAF4 + ["std"], False, (2,)),     # v2 plus exact-2-hop ring statistics (teammate)
    "v2 + ring2,3":        (FAF4 + ["std"], False, (2, 3)),   # v2 plus exact-2- and 3-hop ring statistics
}
GRID = dict(dropout=[0.3, 0.5, 0.7], wd=[1e-3, 1e-2], lr=[1e-3, 1e-2], scale=[False, True])


def standardize(inp, train_idx):
    """Column z-score with mean/std from TRAINING nodes only (no test information)."""
    mu = inp[train_idx].mean(0, keepdim=True)
    sd = inp[train_idx].std(0, keepdim=True).clamp(min=1e-6)
    return (inp - mu) / sd


# ---------------------------------------------------------------- 4. bookkeeping
def done_keys_v2():
    p = os.path.join(OUT, "results.jsonl")
    if not os.path.exists(p):
        return set()
    return {(r["dataset"], r["stage"], r["method"], r.get("cfg", ""), r["run"])
            for r in map(json.loads, open(p, encoding="utf-8"))}


def save_v2(rec):
    with open(os.path.join(OUT, "results.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def make_faf(d_in, c, cfg, dropout=None):
    return FAFMLP(d_in, cfg["hidden"], c, cfg["mlp_layers"], cfg["dropout"] if dropout is None else dropout,
                  cfg.get("ln", False), cfg.get("bn", False)).to(DEVICE)


# ---------------------------------------------------------------- 5. stages
def stage_check(ds):
    x, y, ei, splits = load(ds)
    x, ei = x.to(DEVICE), ei.to(DEVICE)
    ops = sparse_ops(ei, x.size(0))
    K = HP[ds]["faf"]["K"]
    for name, (red, deg) in [("FAF4", (FAF4, False)), ("MS-FAF", (MSFAF, True)), ("v2", (FAF4 + ["std"], False))]:
        a = build_features(x, ei, red, K, deg)
        b = build_fast(x, ops, red, K, deg)
        rel = ((a - b).abs().max() / a.abs().max().clamp(min=1e-12)).item()
        log(f"check {ds:9s} {name:7s} shape {tuple(a.shape)}  max relative difference {rel:.2e}  "
            f"{'OK' if rel < 1e-4 else 'MISMATCH'}")
    dense, sparse = khop_rings_dense(ei, x.size(0), (2, 3)), sparse_rings(ei, x.size(0), (2, 3))
    for k in (2, 3):
        same = set(map(tuple, dense[k].T.tolist())) == set(map(tuple, sparse[k].T.tolist()))
        a = torch.cat(ring_stats_ref(x, dense[k], FAF4 + ["std"]), 1)
        b = torch.cat(ring_stats_fast(x, sparse[k], FAF4 + ["std"]), 1)
        rel = ((a - b).abs().max() / a.abs().max().clamp(min=1e-12)).item()
        log(f"check {ds:9s} ring{k}   pairs {sparse[k].size(1):8d}  same pairs as dense: {same}  "
            f"stats max relative difference {rel:.2e}  {'OK' if same and rel < 1e-4 else 'MISMATCH'}")


def stage_speed(ds, finished):
    x, y, ei, splits = load(ds)
    x, y, ei = x.to(DEVICE), y.to(DEVICE), ei.to(DEVICE)
    hp, c = HP[ds], int(y.max()) + 1
    for mode in ("orig", "fast"):
        for name in ["MLP (no graph)", "FAF4 (paper)", "MS-FAF (ours)", "GCN", "GAT"]:
            todo = [r for r in range(hp["runs"]) if (ds, "speed_" + mode, name, "", r) not in finished]
            if not todo:
                continue
            feat_s, d_in, use_graph, inp = 0.0, x.shape[1], True, x
            if name not in ("GCN", "GAT"):
                red, deg, K, _ = VARIANTS[name]
                K = hp["faf"]["K"] if K is None else K
                if K == 0 or not red:
                    red, deg = [], False
                    inp = x
                else:
                    sync(); t0 = time.perf_counter()
                    if mode == "orig":
                        inp = build_features(x, ei, red, K, deg).contiguous()
                    else:
                        inp = build_fast(x, sparse_ops(ei, x.size(0)), red, K, deg)   # includes building A
                    sync(); feat_s = time.perf_counter() - t0
                d_in, use_graph = inp.shape[1], False
            cfg = hp[name.lower()] if name in ("GCN", "GAT") else hp["faf"]
            log(f"\n=== speed/{mode} | {ds} | {name} | dim {d_in} | feat {feat_s:.3f}s ===")
            fix_seed(123)
            for r in range(hp["runs"]):
                split = splits[0] if len(splits) == 1 else splits[r]
                if name in ("GCN", "GAT"):
                    model = MPNN(x.shape[1], cfg["hidden"], c, cfg["layers"], cfg["dropout"], name.lower(),
                                 cfg.get("res", False), cfg.get("ln", False), cfg.get("bn", False)).to(DEVICE)
                else:
                    model = make_faf(d_in, c, cfg)
                model.reset_parameters()
                if r not in todo:
                    continue
                if mode == "orig":
                    res = run_one(model, inp, ei, y, split, cfg["lr"], cfg["wd"], hp["epochs"], use_graph)
                else:
                    res = run_fast(model, inp, ei, y, split, cfg["lr"], cfg["wd"], hp["epochs"], use_graph)
                res.update(dataset=ds, stage="speed_" + mode, method=name, cfg="", run=r, input_dim=d_in,
                           feat_s=feat_s, params=sum(p.numel() for p in model.parameters()),
                           device=str(DEVICE), amp=(AMP and mode == "fast"))
                save_v2(res)
                log(f"  run {r}: test {100*res['test']:.2f}  val {100*res['val']:.2f}  "
                    f"train {res['train_s']:.2f}s  infer {res['infer_ms']:.2f}ms")


def stage_tune(ds, finished):
    x, y, ei, splits = load(ds)
    x, y, ei = x.to(DEVICE), y.to(DEVICE), ei.to(DEVICE)
    hp, c = HP[ds], int(y.max()) + 1
    cfg0, K = hp["faf"], hp["faf"]["K"]
    ops = sparse_ops(ei, x.size(0))
    rings = None
    for name, spec in CANDIDATES.items():
        red, deg, hops = (spec + ((),))[:3]
        if os.environ.get("CANDS") and name not in os.environ["CANDS"].split("|"):
            continue                                        # lets short GPU jobs split the grid
        if hops and rings is None:
            rings = sparse_rings(ei, x.size(0), (2, 3))
        base = build_fast(x, ops, red, K, deg, rings, hops)
        for dropout, wd, lr, scale in itertools.product(*GRID.values()):
            if os.environ.get("SCALES") and str(int(scale)) not in os.environ["SCALES"]:
                continue                                    # half the grid per job
            key = f"do={dropout},wd={wd},lr={lr},scale={int(scale)}"
            todo = [r for r in range(hp["runs"]) if (ds, "tune", name, key, r) not in finished]
            if not todo:
                continue
            log(f"=== tune | {ds} | {name} | {key} ===")
            fix_seed(123)
            for r in range(hp["runs"]):
                split = splits[0] if len(splits) == 1 else splits[r]
                model = make_faf(base.shape[1], c, cfg0, dropout)
                model.reset_parameters()
                if r not in todo:
                    continue
                inp = standardize(base, split["train"].to(DEVICE)) if scale else base
                res = run_fast(model, inp, ei, y, split, lr, wd, hp["epochs"], False)
                res.update(dataset=ds, stage="tune", method=name, cfg=key, run=r, input_dim=base.shape[1],
                           params=sum(p.numel() for p in model.parameters()), device=str(DEVICE), amp=AMP)
                save_v2(res)


# ---------------------------------------------------------------- 6. report
def stage_report():
    p = os.path.join(OUT, "results.jsonl")
    R = [json.loads(l) for l in open(p, encoding="utf-8")]
    lines = []
    g = {}
    for r in R:
        g.setdefault((r["dataset"], r["stage"], r["method"], r.get("cfg", "")), []).append(r)
    sd = lambda a: float(np.std(a, ddof=1)) if len(a) > 1 else 0.0
    lines.append("SPEED (same GPU; ms/epoch = train_s / epochs)")
    for (ds, st, m, cfg), rs in sorted(g.items()):
        if st.startswith("speed"):
            ep = HP[ds]["epochs"]
            t = [100 * r["test"] for r in rs]
            lines.append(f"{ds},{st},{m},runs={len(rs)},test={np.mean(t):.2f}±{sd(t):.2f},"
                         f"feat_s={rs[0]['feat_s']:.4f},ms_per_epoch={1000*np.mean([r['train_s'] for r in rs])/ep:.2f},"
                         f"infer_ms={np.mean([r['infer_ms'] for r in rs]):.2f},mem_mb={np.mean([r['mem_mb'] for r in rs]):.0f}")
    lines.append("\nTUNE (best setting per candidate chosen by mean VALIDATION accuracy)")
    best = {}
    for (ds, st, m, cfg), rs in g.items():
        if st != "tune" or len(rs) < HP[ds]["runs"]:
            continue
        v = np.mean([r["val"] for r in rs])
        if (ds, m) not in best or v > best[(ds, m)][0]:
            best[(ds, m)] = (v, cfg, rs)
    for (ds, m), (v, cfg, rs) in sorted(best.items()):
        t = [100 * r["test"] for r in rs]; f = [100 * r["f1"] for r in rs]
        lines.append(f"{ds},{m},{cfg},val={100*v:.2f},test={np.mean(t):.2f}±{sd(t):.2f},f1={np.mean(f):.2f}±{sd(f):.2f}")
    open(os.path.join(OUT, "report.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    json.dump({f"{k[0]}|{k[1]}": {"cfg": c, "val": v, "test": [r["test"] for r in rs], "f1": [r["f1"] for r in rs]}
               for k, (v, c, rs) in best.items()}, open(os.path.join(OUT, "best.json"), "w"), indent=1)
    log("\n".join(lines))


def stage_feattime():
    """Fair timing of the feature builders: one warm-up call, then the median of 7 timed calls."""
    import statistics

    rows = []
    for ds in ["cora", "citeseer", "chameleon"]:
        x, y, ei, _ = load(ds)
        x, ei = x.to(DEVICE), ei.to(DEVICE)
        K = HP[ds]["faf"]["K"]
        for name, red, deg in [("FAF4 (paper)", FAF4, False), ("MS-FAF (ours)", MSFAF, True), ("MS-FAF v2", FAF4 + ["std"], False)]:
            for mode in ("orig", "fast"):
                f = (lambda: build_features(x, ei, red, K, deg)) if mode == "orig" else \
                    (lambda: build_fast(x, sparse_ops(ei, x.size(0)), red, K, deg))
                f(); sync()                                   # warm-up (CUDA / cuSPARSE initialisation)
                ts = []
                for _ in range(7):
                    sync(); t0 = time.perf_counter(); f(); sync(); ts.append(time.perf_counter() - t0)
                ms = 1000 * statistics.median(ts)
                rows.append(dict(dataset=ds, method=name, mode=mode, feat_ms=ms))
                log(f"{ds:10s} {name:14s} {mode:5s} {ms:8.2f} ms")
    json.dump(rows, open(os.path.join(OUT, "feattime.json"), "w"), indent=1)


def welch(a, b):
    a, b = np.asarray(a), np.asarray(b)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    t = (a.mean() - b.mean()) / math.sqrt(va + vb) if va + vb > 0 else 0.0
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if va + vb > 0 else 1
    # two-sided p from the t distribution (scipy if present, else normal approximation)
    try:
        from scipy import stats
        p = 2 * stats.t.sf(abs(t), df)
    except Exception:
        p = math.erfc(abs(t) / math.sqrt(2))
    return t, p


def stage_analyze():
    """Merge results, speed table, best tuned setting per candidate (by validation), Welch t-tests."""
    import glob

    root = OUT
    R = []
    for p in glob.glob(os.path.join(root, "results.jsonl")) + glob.glob(os.path.join(root, "*", "results.jsonl")):
        R += [json.loads(l) for l in open(p)]
    EP = {"cora": 500, "citeseer": 500, "chameleon": 200}
    RUNS = {"cora": 5, "citeseer": 5, "chameleon": 10}
    DS = ["cora", "citeseer", "chameleon"]
    sd = lambda a: float(np.std(a, ddof=1)) if len(a) > 1 else 0.0



    g = {}
    for r in R:
        g.setdefault((r["dataset"], r["stage"], r["method"], r.get("cfg", "")), []).append(r)

    out = {"speed": {}, "tune_best": {}, "tests": {}}
    log("== SPEED: same GPU, paper hyperparameters ==")
    log(f"{'dataset':10s} {'method':16s} {'mode':5s} {'test':>13s} {'feat ms':>8s} {'ms/epoch':>9s} {'infer ms':>9s} {'mem MB':>7s}")
    for ds in DS:
        for m in ["MLP (no graph)", "FAF4 (paper)", "MS-FAF (ours)", "GCN", "GAT"]:
            for mode in ("orig", "fast"):
                rs = g.get((ds, "speed_" + mode, m, ""), [])
                if not rs:
                    continue
                t = [100 * r["test"] for r in rs]
                row = dict(runs=len(rs), test_m=np.mean(t), test_s=sd(t), feat_ms=1000 * rs[0]["feat_s"],
                           ms_epoch=1000 * np.mean([r["train_s"] for r in rs]) / EP[ds],
                           infer_ms=np.mean([r["infer_ms"] for r in rs]), mem_mb=np.mean([r["mem_mb"] for r in rs]),
                           f1_m=100 * np.mean([r["f1"] for r in rs]), f1_s=100 * sd([r["f1"] for r in rs]), test=t)
                out["speed"][f"{ds}|{m}|{mode}"] = row
                log(f"{ds:10s} {m:16s} {mode:5s} {row['test_m']:6.2f}±{row['test_s']:4.2f} {row['feat_ms']:8.1f} "
                      f"{row['ms_epoch']:9.2f} {row['infer_ms']:9.2f} {row['mem_mb']:7.0f}")

    log("\n== TUNING: best setting per candidate by mean validation accuracy ==")
    cands = sorted({k[2] for k in g if k[1] == "tune"})
    for ds in DS:
        for m in cands:
            best = None
            for (d, st, mm, cfg), rs in g.items():
                if d == ds and st == "tune" and mm == m and len(rs) >= RUNS[ds]:
                    v = np.mean([r["val"] for r in rs])
                    if best is None or v > best[0]:
                        best = (v, cfg, rs)
            if best is None:
                continue
            v, cfg, rs = best
            rs = sorted(rs, key=lambda r: r["run"])
            t = [100 * r["test"] for r in rs]; f = [100 * r["f1"] for r in rs]
            n_cfg = len({k[3] for k in g if k[0] == ds and k[1] == "tune" and k[2] == m and len(g[k]) >= RUNS[ds]})
            out["tune_best"][f"{ds}|{m}"] = dict(cfg=cfg, val=100 * v, n_cfg=n_cfg, test_m=np.mean(t), test_s=sd(t),
                                                  f1_m=np.mean(f), f1_s=sd(f), test=t, f1=f,
                                                  ms_epoch=1000 * np.mean([r["train_s"] for r in rs]) / EP[ds])
            log(f"{ds:10s} {m:20s} {cfg:32s} val {100*v:6.2f}  test {np.mean(t):6.2f}±{sd(t):4.2f}  F1 {np.mean(f):6.2f}±{sd(f):4.2f}")

    # which MS-FAF candidate do we carry forward? the one with the best mean validation accuracy over the 3 datasets
    ms = [c for c in cands if c.startswith("MS-FAF")]
    if ms and all(f"{ds}|{c}" in out["tune_best"] for ds in DS for c in ms):
        avg_val = {c: np.mean([out["tune_best"][f"{ds}|{c}"]["val"] for ds in DS]) for c in ms}
        pick = max(avg_val, key=avg_val.get)
        out["picked"] = pick
        log(f"\nPicked by average validation accuracy: {pick}  ({', '.join(f'{c} {v:.2f}' for c, v in avg_val.items())})")
        log("\n== MS-FAF (picked) vs FAF4: difference in test accuracy, Welch t-test ==")
        for ds in DS:
            a = out["tune_best"][f"{ds}|{pick}"]["test"]
            for base_name, b in [("FAF4 (retuned)", out["tune_best"].get(f"{ds}|FAF4 (retuned)", {}).get("test")),
                                 ("FAF4 (paper, fast)", out["speed"].get(f"{ds}|FAF4 (paper)|fast", {}).get("test"))]:
                if b is None:
                    continue
                t, p = welch(a, b)
                out["tests"][f"{ds}|{base_name}"] = dict(diff=np.mean(a) - np.mean(b), t=t, p=p)
                log(f"{ds:10s} vs {base_name:20s} diff {np.mean(a)-np.mean(b):+6.2f}  t {t:+5.2f}  p {p:.3f}")

    # ring candidates (teammate's idea) are reported separately, so they do not change the earlier pick
    rings_c = [c for c in cands if "ring" in c]
    if rings_c:
        log("\n== Ring statistics vs FAF4 (retuned) and vs MS-FAF v2: difference in test accuracy, Welch t-test ==")
        for c in rings_c:
            for ds in DS:
                if out["tune_best"].get(f"{ds}|{c}", {}).get("n_cfg", 0) < 24:
                    continue                                # grid not finished yet
                a = out["tune_best"][f"{ds}|{c}"]["test"]
                for base_name in ("FAF4 (retuned)", "MS-FAF v2"):
                    b = out["tune_best"].get(f"{ds}|{base_name}", {}).get("test")
                    if b is None:
                        continue
                    t, p = welch(a, b)
                    out["tests"][f"{ds}|{c}|{base_name}"] = dict(diff=np.mean(a) - np.mean(b), t=t, p=p)
                    log(f"{ds:10s} {c:14s} vs {base_name:16s} diff {np.mean(a)-np.mean(b):+6.2f}  t {t:+5.2f}  p {p:.3f}")

    json.dump(out, open(os.path.join(root, "analysis_v2.json"), "w"), indent=1, default=float)


# ---------------------------------------------------------------- 7. demo (the presentation video)
def stage_demo():
    """A narrated real run on Chameleon: features (original vs faster builder), training (original vs faster
    loop), the tuned feature sets on all 10 splits, then the full tuned results from analysis_v2.json."""
    say = lambda *a: log(*a)
    bar = lambda: say("-" * 86)
    gpu = torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU"
    say("Group 12 · Fixed Aggregation Features · improved code · live run on OSC Cardinal")
    say(f"python {sys.version.split()[0]} · torch {torch.__version__} · {gpu} · node {os.uname().nodename}")
    bar()
    say("[1] Load Chameleon (filtered, 10 fixed splits) - the heterophilic graph, where spread should matter")
    x, y, ei, splits = load("chameleon")
    x, y, ei = x.to(DEVICE), y.to(DEVICE), ei.to(DEVICE)
    hp, c, K = HP["chameleon"], int(y.max()) + 1, HP["chameleon"]["faf"]["K"]
    e = ei[:, ei[0] != ei[1]]
    say(f"    nodes {x.shape[0]} · edges {e.shape[1] // 2} · features {x.shape[1]} · classes {c} · "
        f"edge homophily {(y[e[0]] == y[e[1]]).float().mean():.2f}")
    bar()
    say("[2] Fixed features, built once: original builder vs faster sparse builder (median of 5, ms)")
    ops = sparse_ops(ei, x.size(0))
    def timed(f):
        f(); sync(); ts = []
        for _ in range(5):
            sync(); t0 = time.perf_counter(); z = f(); sync(); ts.append(time.perf_counter() - t0)
        return z, 1000 * sorted(ts)[2]
    rd, t_rd = timed(lambda: khop_rings_dense(ei, x.size(0), (2,)))
    rs, t_rs = timed(lambda: sparse_rings(ei, x.size(0), (2,)))
    say(f"    exact-2-hop rings: {rs[2].size(1)} pairs · teammate's dense {t_rd:.1f} ms -> sparse {t_rs:.1f} ms"
        f" · same pairs: {set(map(tuple, rd[2].T.tolist())) == set(map(tuple, rs[2].T.tolist()))}")
    feats = {}
    for name, red, deg, hops in [("FAF4 (paper)", FAF4, False, ()), ("MS-FAF v2", FAF4 + ["std"], False, ()),
                                 ("v2 + ring2", FAF4 + ["std"], False, (2,))]:
        if hops:
            a, t_a = timed(lambda: torch.cat([x] + ring_stats_ref(x, rd[2], red) + [build_features(x, ei, red, K)[:, x.size(1):]], 1))
        else:
            a, t_a = timed(lambda: build_features(x, ei, red, K, deg))
        b, t_b = timed(lambda: build_fast(x, ops, red, K, deg, rs, hops))
        rel = ((a - b).abs().max() / a.abs().max()).item()
        feats[name] = b
        say(f"    {name:13s} {'+'.join(red):18s} {'ring2 ' if hops else '      '}K={K} -> {b.shape[1]:6d} columns · "
            f"{t_a:6.2f} -> {t_b:5.2f} ms · same values: {'yes' if rel < 1e-4 else 'NO'}")
    bar()
    how = "bf16, GPU bookkeeping" if DEVICE.type == "cuda" else "no per-epoch sync or sklearn call; CPU, so no bf16"
    say(f"[3] Train FAF4 + MLP on split 0, paper settings: original loop vs faster loop ({how})")
    f0, s0 = hp["faf"], splits[0]
    for mode in ("original", "faster"):
        fix_seed(123)
        m = make_faf(feats["FAF4 (paper)"].shape[1], c, f0); m.reset_parameters()
        run = run_one if mode == "original" else run_fast
        r = run(m, feats["FAF4 (paper)"], ei, y, s0, f0["lr"], f0["wd"], hp["epochs"], False)
        say(f"    {mode:8s} loop  {1000 * r['train_s'] / hp['epochs']:5.2f} ms/epoch · best valid {100 * r['val']:.1f}% "
            f"at epoch {r['best_epoch']} -> test {100 * r['test']:.1f}%")
    bar()
    best = {}
    ap = os.path.join(OUT, "analysis_v2.json")
    A = json.load(open(ap)) if os.path.exists(ap) else {}
    for name, key in [("FAF4 (paper)", "FAF4 (retuned)"), ("MS-FAF v2", "MS-FAF v2"), ("v2 + ring2", "v2 + ring2")]:
        cfg = A.get("tune_best", {}).get(f"chameleon|{key}", {}).get("cfg")
        best[name] = dict(kv.split("=") for kv in cfg.split(",")) if cfg else None
    nsp = int(os.environ.get("DEMO_SPLITS", hp["runs"]))
    say(f"[4] Chameleon splits 1-{nsp}, each feature set with its validation-chosen setting (faster loop)"
        + ("" if nsp == hp["runs"] else f" - {nsp} of 10 splits to fit the CPU time limit"))
    say(f"    {'feature set':13s} {'setting (chosen on validation)':32s} {f'splits 1-{nsp}, test %':45s} mean")
    for name, z in feats.items():
        b = best[name] or dict(do=f0["dropout"], wd=f0["wd"], lr=f0["lr"], scale="0")
        fix_seed(123); accs = []
        for r in range(nsp):
            sp = splits[r]
            m = make_faf(z.shape[1], c, f0, float(b["do"])); m.reset_parameters()
            inp = standardize(z, sp["train"].to(DEVICE)) if b["scale"] == "1" else z
            accs.append(100 * run_fast(m, inp, ei, y, sp, float(b["lr"]), float(b["wd"]), hp["epochs"], False)["test"])
        cfg = f"do {b['do']} wd {b['wd']} lr {b['lr']} scale {b['scale']}"
        say(f"  > {name.replace(' (paper)', ''):11s} {cfg:32s} {' '.join(f'{a:4.0f}' for a in accs)}  {np.mean(accs):5.2f}")
    bar()
    if A.get("tune_best"):
        say("[5] Full study (OSC H100): test accuracy %, each feature set tuned the same way (24 settings, validation)")
        say(f"    {'feature set':20s}{'Cora':>16s}{'CiteSeer':>16s}{'Chameleon':>16s}")
        for m in ["FAF4 (retuned)", "MS-FAF (retuned)", "MS-FAF v2", "v2 + ring2", "v2 + ring2,3"]:
            full = lambda d: A["tune_best"].get(f"{d}|{m}", {}).get("n_cfg", 24) >= 24   # only finished grids
            cells = "".join(f"{A['tune_best'][f'{d}|{m}']['test_m']:>9.2f} ± {A['tune_best'][f'{d}|{m}']['test_s']:4.2f}"
                            if f"{d}|{m}" in A["tune_best"] and full(d) else f"{'pending':>16s}" for d in DS_ALL)
            say(f"    {m:20s}{cells}")
        tests = A.get("tests", {})
        line = " · ".join(f"{d} {tests[f'{d}|FAF4 (retuned)']['diff']:+.2f} (p {tests[f'{d}|FAF4 (retuned)']['p']:.2f})"
                          for d in DS_ALL if f"{d}|FAF4 (retuned)" in tests)
        if line:
            say(f"    MS-FAF v2 - FAF4: {line}")
        line = " · ".join(f"{d} {tests[f'{d}|v2 + ring2|MS-FAF v2']['diff']:+.2f} (p {tests[f'{d}|v2 + ring2|MS-FAF v2']['p']:.2f})"
                          for d in DS_ALL if f"{d}|v2 + ring2|MS-FAF v2" in tests)
        if line:
            say(f"    ring2 - MS-FAF v2: {line}")
        bar()
    say("Done. Rows [2]-[4] were computed live in this run; table [5] is read from the saved OSC study.")


DS_ALL = ["cora", "citeseer", "chameleon"]


if __name__ == "__main__":
    stages = sys.argv[1].split(",") if len(sys.argv) > 1 else ["main", "ablation", "hops"]
    if set(stages) & _V2_STAGES:
        log(f"\n##### improved code start {time.ctime()} | torch {torch.__version__} | device {DEVICE} "
            f"{torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else ''} | amp {AMP} | stages {stages}")
        for ds in os.environ.get("DATASETS", "cora,citeseer,chameleon").split(","):
            finished = done_keys_v2()
            if "check" in stages:
                stage_check(ds)
            if "speed" in stages:
                stage_speed(ds, finished)
            if "tune" in stages:
                stage_tune(ds, finished)
        if "report" in stages or {"speed", "tune"} <= set(stages):
            stage_report()
        if "feattime" in stages:
            stage_feattime()
        if "analyze" in stages:
            stage_analyze()
        if "demo" in stages:
            stage_demo()
        log(f"##### improved code finished {time.ctime()}")
        sys.exit(0)
    # ---------------- original reproduction (unchanged)
    stages = sys.argv[1].split(",") if len(sys.argv) > 1 else ["main", "ablation", "hops"]
    if stages == ["prep"]:            # download the datasets only (login node has internet)
        for ds in ["chameleon", "cora", "citeseer"]:
            x, y, ei, sp = load(ds)
            log(f"prep {ds}: nodes {x.shape[0]} feats {x.shape[1]} edges(with self-loops) {ei.shape[1]} classes {int(y.max())+1} splits {len(sp)}")
        sys.exit(0)
    log(f"\n##### start {time.ctime()} | python {platform.python_version()} | torch {torch.__version__} | "
        f"device {DEVICE} {torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else ''} | ablation runs {ABLATION_RUNS} | threads {torch.get_num_threads()} | stages {stages}")
    order = ["MLP (no graph)", "FAF4 (paper)", "MS-FAF (ours)", "GCN", "GAT"] + \
            [k for k, v in VARIANTS.items() if v[3] != "main"]
    if os.environ.get("METHODS"):        # run only these methods ("|"-separated), for parallel jobs
        order = os.environ["METHODS"].split("|")
    for ds in os.environ.get("DATASETS", "chameleon,cora,citeseer").split(","):
        experiment(ds, order, stages)
        summary()
    log(f"##### finished {time.ctime()}")
