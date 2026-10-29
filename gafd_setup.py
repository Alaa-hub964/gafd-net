# Cell 1: setup
import torch, numpy as np, pandas as pd, random, os, json, time
print("torch", torch.__version__, "| cuda:", torch.cuda.is_available())
import torch_geometric; print("PyG", torch_geometric.__version__)
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
import torch.nn as nn, torch.nn.functional as F, copy, gc
from scipy import stats


# Cell 5: graph builders (plain dict graphs: x, ei, y, masks)
import torch.nn as nn, torch.nn.functional as F, copy
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

def split_masks(y, seed):
    idx = np.arange(len(y))
    tr, rest = train_test_split(idx, test_size=0.4, stratify=y, random_state=seed)
    va, te = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=seed)
    m = {}
    for k, ii in (("train", tr), ("val", va), ("test", te)):
        mk = np.zeros(len(y), bool); mk[ii] = True; m[k] = mk
    return m

def zscore(x, fit_mask=None):
    ref = x if fit_mask is None else x[fit_mask]
    mu, sd = ref.mean(0, keepdims=True), ref.std(0, keepdims=True) + 1e-6
    return ((x - mu) / sd).astype(np.float32)

def finish(x, ei, y, seed, tx_key="transaction"):
    m = split_masks(y, seed)
    x[tx_key] = zscore(x[tx_key], m["train"])
    for k in x:
        if k != tx_key: x[k] = zscore(x[k])
    return {"x": {k: torch.tensor(v) for k, v in x.items()},
            "ei": {k: torch.tensor(v, dtype=torch.long) for k, v in ei.items()},
            "y": torch.tensor(y, dtype=torch.long),
            "mask": {k: torch.tensor(v) for k, v in m.items()}}

def build_paysim(ps, seed):
    n = len(ps)
    cols = ["step", "amount", "oldbalanceOrg", "newbalanceOrig", "newbalanceDest", "oldbalanceDest"]  # index 4 = newbalanceDest
    X = ps[cols].astype(float).values
    X[:, 1:] = np.log1p(X[:, 1:])
    X = np.hstack([X, pd.get_dummies(ps["type"]).values.astype(float)])
    codes, uniq = pd.factorize(pd.concat([ps["nameOrig"], ps["nameDest"]], ignore_index=True))
    o, d = codes[:n], codes[n:]
    A = np.log1p(np.stack([np.bincount(o, minlength=len(uniq)), np.bincount(d, minlength=len(uniq))], 1)).astype(float)
    t = np.arange(n)
    ei = {("account", "sends", "transaction"): np.stack([o, t]),
          ("account", "receives", "transaction"): np.stack([d, t]),
          ("transaction", "rev_sends", "account"): np.stack([t, o]),
          ("transaction", "rev_receives", "account"): np.stack([t, d])}
    return finish({"transaction": X, "account": A}, ei, ps["isFraud"].values.astype(int), seed)

def build_elliptic(ef, ec, ee, seed):
    lab = ec[ec["class"] != "unknown"].reset_index(drop=True)
    ids = lab["txId"].values
    pos = {v: i for i, v in enumerate(ids)}
    X = ef.set_index(0).loc[ids].values[:, 1:].astype(float)      # drop time-step column -> 165 features
    y = (lab["class"].astype(str) == "1").values.astype(int)
    a = ee["txId1"].map(pos); b = ee["txId2"].map(pos)
    ok = a.notna() & b.notna()
    a, b = a[ok].astype(int).values, b[ok].astype(int).values
    ei = {("transaction", "to", "transaction"): np.stack([np.concatenate([a, b]), np.concatenate([b, a])])}
    return finish({"transaction": X}, ei, y, seed)

def build_ieee(ie, seed):
    y = ie["isFraud"].values.astype(int)
    df = ie.drop(columns=["TransactionID", "isFraud"]).copy()
    for c in df.columns:
        if df[c].dtype == object: df[c] = pd.factorize(df[c])[0].astype(float)
    df = df.fillna(df.median(numeric_only=True)).fillna(0)
    X = df.values.astype(float)
    n = len(ie); t = np.arange(n)
    card = pd.factorize(ie["card1"].fillna(-1))[0]
    acct = pd.factorize(ie["card1"].fillna(-1).astype(str) + "_" + ie["addr1"].fillna(-1).astype(str))[0]
    amt = np.log1p(ie["TransactionAmt"].values)
    def nodefeat(codes):
        k = codes.max() + 1
        deg = np.bincount(codes, minlength=k); mean = np.bincount(codes, weights=amt, minlength=k) / np.maximum(deg, 1)
        return np.stack([np.log1p(deg), mean], 1)
    ei = {("card", "used_in", "transaction"): np.stack([card, t]),
          ("account", "sends", "transaction"): np.stack([acct, t]),
          ("transaction", "rev_used_in", "card"): np.stack([t, card]),
          ("transaction", "rev_sends", "account"): np.stack([t, acct])}
    return finish({"transaction": X, "card": nodefeat(card), "account": nodefeat(acct)}, ei, y, seed)

# Cell 6: model (same architecture as the paper) + local training + metrics
class SimpleHGNN(nn.Module):
    def __init__(self, in_channels_dict, hidden=128, out_dim=64, dropout=0.3):
        super().__init__()
        self.dropout = dropout
        self.input_proj = nn.ModuleDict({nt: nn.Sequential(nn.Linear(c, hidden), nn.ReLU(), nn.LayerNorm(hidden)) for nt, c in in_channels_dict.items()})
        self.msg_proj = nn.ModuleDict({nt: nn.Linear(hidden, hidden) for nt in in_channels_dict})
        self.update_proj = nn.ModuleDict({nt: nn.Sequential(nn.Linear(hidden * 2, hidden), nn.ReLU(), nn.LayerNorm(hidden)) for nt in in_channels_dict})
        self.out_proj = nn.ModuleDict({nt: nn.Linear(hidden, out_dim) for nt in in_channels_dict})
    def forward(self, x_dict, edge_index_dict):
        h = {nt: self.input_proj[nt](x) for nt, x in x_dict.items() if nt in self.input_proj}
        agg = {nt: torch.zeros_like(h[nt]) for nt in h}
        cnt = {nt: torch.zeros(h[nt].shape[0], 1, device=h[nt].device) for nt in h}
        for (s, _, d), ei in edge_index_dict.items():
            if s not in h or d not in h or ei.shape[1] == 0: continue
            si, di = ei[0], ei[1]
            msg = self.msg_proj[s](h[s][si])
            agg[d].scatter_add_(0, di.unsqueeze(1).expand_as(msg), msg)
            cnt[d].scatter_add_(0, di.unsqueeze(1), torch.ones(di.shape[0], 1, device=di.device))
        out = {}
        for nt in h:
            upd = self.update_proj[nt](torch.cat([h[nt], agg[nt] / cnt[nt].clamp(min=1)], -1))
            upd = F.dropout(upd, p=self.dropout, training=self.training)
            out[nt] = self.out_proj[nt](upd + h[nt])
        return out

class GAFDNet(nn.Module):
    def __init__(self, in_channels_dict, hidden=128, emb_dim=64, dropout=0.3):
        super().__init__()
        self.encoder = SimpleHGNN(in_channels_dict, hidden, emb_dim, dropout)
        self.classifier = nn.Sequential(nn.Linear(emb_dim, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, 2))
    def forward(self, x_dict, edge_index_dict):
        emb = self.encoder(x_dict, edge_index_dict)
        return self.classifier(emb["transaction"]), emb

def to_dev(g):
    return {"x": {k: v.to(device) for k, v in g["x"].items()},
            "ei": {k: v.to(device) for k, v in g["ei"].items()},
            "y": g["y"].to(device), "mask": {k: v.to(device) for k, v in g["mask"].items()}}

@torch.no_grad()
def predict(model, g):
    model.eval()
    logits, _ = model(g["x"], g["ei"])
    return torch.softmax(logits, -1)[:, 1]

def metrics(p, y, thr):
    p, y = p.cpu().numpy(), y.cpu().numpy()
    pred = (p >= thr).astype(int)
    fp = ((pred == 1) & (y == 0)).sum(); tn = ((pred == 0) & (y == 0)).sum()
    return {"auc": roc_auc_score(y, p), "ap": average_precision_score(y, p),
            "f1": f1_score(y, pred, zero_division=0), "fpr": fp / max(fp + tn, 1)}

def best_thr(p, y):
    p, y = p.cpu().numpy(), y.cpu().numpy()
    grid = np.unique(np.quantile(p, np.linspace(0.5, 0.9995, 200)))
    return max(grid, key=lambda t: f1_score(y, (p >= t).astype(int), zero_division=0))

def class_weights(y_train):
    pos = int(y_train.sum()); neg = len(y_train) - pos
    return torch.tensor([1.0, min(100.0, neg / max(pos, 1))], device=device)

def train_local(g, seed, epochs=150, lr=1e-3, wd=1e-4, hidden=128, verbose=True):
    set_seed(seed)
    model = GAFDNet({k: v.shape[1] for k, v in g["x"].items()}, hidden=hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)  # original notebook used Adam, not AdamW
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    tr, va, te = g["mask"]["train"], g["mask"]["val"], g["mask"]["test"]
    w = class_weights(g["y"][tr]); best, best_state = -1, None
    for ep in range(1, epochs + 1):
        model.train(); opt.zero_grad()
        logits, _ = model(g["x"], g["ei"])
        loss = F.cross_entropy(logits[tr], g["y"][tr], weight=w)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step()
        if ep % 30 == 0:
            p = predict(model, g); v = roc_auc_score(g["y"][va].cpu().numpy(), p[va].cpu().numpy())
            if v > best: best, best_state = v, copy.deepcopy(model.state_dict())
            if verbose: print(f"  ep {ep:3d} loss {loss.item():.4f} val AUC {v:.4f}")
    model.load_state_dict(best_state)
    p = predict(model, g); thr = 0.5  # original notebook evaluated at threshold 0.5
    return model, metrics(p[te], g["y"][te], thr)

import gc, json
from torch.nn.utils import parameters_to_vector as p2v, vector_to_parameters as v2p
from scipy import stats

# ---------- partitions + client subgraphs ----------
def partition(y, K, protocol, seed):
    rng = np.random.RandomState(seed); n = len(y)
    if protocol[0] == "iid":
        return [np.sort(p) for p in np.array_split(rng.permutation(n), K)]
    alpha = protocol[1]; parts = [[] for _ in range(K)]
    for c in (0, 1):
        ic = rng.permutation(np.where(y == c)[0])
        p = rng.dirichlet([alpha] * K)
        cuts = (np.cumsum(p) * len(ic)).astype(int)[:-1]
        for k, chunk in enumerate(np.split(ic, cuts)): parts[k].extend(chunk.tolist())
    return [np.array(sorted(p), dtype=np.int64) for p in parts]

def make_client_graph(g, idx):
    idx_t = torch.as_tensor(idx, dtype=torch.long)
    n = g["x"]["transaction"].shape[0]
    tx_map = torch.full((n,), -1, dtype=torch.long); tx_map[idx_t] = torch.arange(len(idx_t))
    keep = {}
    for (s, r, d), e in g["ei"].items():
        if s != "transaction" and d == "transaction":
            keep.setdefault(s, []).append(e[0][tx_map[e[1]] >= 0])
        elif s == "transaction" and d != "transaction":
            keep.setdefault(d, []).append(e[1][tx_map[e[0]] >= 0])
    maps, x = {"transaction": tx_map}, {"transaction": g["x"]["transaction"][idx_t]}
    for t, lst in keep.items():
        k = torch.unique(torch.cat(lst))
        m = torch.full((g["x"][t].shape[0],), -1, dtype=torch.long); m[k] = torch.arange(len(k))
        maps[t] = m; x[t] = g["x"][t][k]
    ei = {}
    for (s, r, d), e in g["ei"].items():
        a, b = maps[s][e[0]], maps[d][e[1]]
        ok = (a >= 0) & (b >= 0)
        ei[(s, r, d)] = torch.stack([a[ok], b[ok]])
    return {"x": x, "ei": ei, "y": g["y"][idx_t], "mask": {k: v[idx_t] for k, v in g["mask"].items()}}

# ---------- training pieces ----------
def local_epochs(model, g, epochs, lr, wd=1e-4):
    tr = g["mask"]["train"]
    if int(tr.sum()) == 0: return
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    w = class_weights(g["y"][tr]); model.train()
    for _ in range(epochs):
        opt.zero_grad()
        logits, _ = model(g["x"], g["ei"])
        loss = F.cross_entropy(logits[tr], g["y"][tr], weight=w)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()

def eval_split(model, gfull, split):
    p = predict(model, gfull); mk = gfull["mask"][split]
    return metrics(p[mk], gfull["y"][mk], 0.5)

def eps_rdp(z, rounds, delta=1e-5):
    """Gaussian mechanism, RDP accounting, no subsampling (all K clients every round)."""
    if z <= 0: return float("inf")
    a = np.concatenate([np.linspace(1.01, 10, 400), np.arange(11, 512)])
    return float(np.min(rounds * a / (2 * z * z) + np.log(1 / delta) / (a - 1)))

def fed_train(g_cpu, seed, gfull, K=5, rounds=15, E=10, protocol=("dirichlet", 0.5),
              mode="fedavg", clip=1.0, z=0.0, sigma=0.005, lr=1e-3):
    """mode: fedavg | legacy (raw Gaussian noise on uploads, NO formal DP) | dp (clip + Gaussian, client-level)"""
    set_seed(seed)
    parts = partition(g_cpu["y"].numpy(), K, protocol, seed)
    clients = [to_dev(make_client_graph(g_cpu, p)) for p in parts if len(p) > 0]
    dims = {k: v.shape[1] for k, v in g_cpu["x"].items()}
    gm = GAFDNet(dims).to(device); gvec = p2v(gm.parameters()).detach().clone()
    best, best_vec, norms = -1, None, []
    for r in range(rounds):
        deltas = []
        for c in clients:
            m = GAFDNet(dims).to(device); v2p(gvec.clone(), m.parameters())
            local_epochs(m, c, E, lr)
            lv = p2v(m.parameters()).detach()
            if mode == "legacy": lv = lv + sigma * torch.randn_like(lv)
            d = lv - gvec; norms.append(d.norm().item())
            if mode == "dp": d = d * min(1.0, clip / (d.norm().item() + 1e-12))
            deltas.append(d)
            del m
        avg = torch.stack(deltas).mean(0)
        if mode == "dp" and z > 0: avg = avg + torch.randn_like(avg) * z * clip / len(clients)
        gvec = gvec + avg
        v2p(gvec.clone(), gm.parameters())
        va = roc_auc_score(gfull["y"][gfull["mask"]["val"]].cpu().numpy(),
                           predict(gm, gfull)[gfull["mask"]["val"]].cpu().numpy())
        if va > best: best, best_vec = va, gvec.clone()
    v2p(best_vec.clone(), gm.parameters())
    res = eval_split(gm, gfull, "test"); res["mean_update_norm"] = float(np.mean(norms))
    del clients; torch.cuda.empty_cache(); gc.collect()
    return res

def local_shards(g_cpu, seed, gfull, K=5, protocol=("dirichlet", 0.5), epochs=150, lr=1e-3):
    """Each institution trains alone on its own shard; evaluated on the pooled test set. Mean over institutions."""
    set_seed(seed)
    parts = partition(g_cpu["y"].numpy(), K, protocol, seed)
    dims = {k: v.shape[1] for k, v in g_cpu["x"].items()}; out = []
    for p in parts:
        if len(p) == 0: continue
        c = to_dev(make_client_graph(g_cpu, p)); m = GAFDNet(dims).to(device)
        local_epochs(m, c, epochs, lr); out.append(eval_split(m, gfull, "test"))
        del c, m; torch.cuda.empty_cache()
    return {k: float(np.mean([o[k] for o in out])) for k in out[0]}

# ---------- experiment runners ----------
METHODS = ["central", "local_shards", "fedavg", "legacy_noise"]

def run_experiments(name, builder, seeds, K=5, protocol=("dirichlet", 0.5)):
    R = {m: [] for m in METHODS}
    for s in seeds:
        t0 = time.time(); g_cpu = builder(s); gfull = to_dev(g_cpu)
        R["central"].append(train_local(gfull, s, verbose=False)[1])
        R["local_shards"].append(local_shards(g_cpu, s, gfull, K, protocol))
        R["fedavg"].append(fed_train(g_cpu, s, gfull, K, protocol=protocol, mode="fedavg"))
        R["legacy_noise"].append(fed_train(g_cpu, s, gfull, K, protocol=protocol, mode="legacy"))
        print(f"[{name}] seed {s}: " + " | ".join(f"{m} AUC {R[m][-1]['auc']:.4f}" for m in METHODS) + f"  ({time.time()-t0:.0f}s)")
        del gfull, g_cpu; torch.cuda.empty_cache(); gc.collect()
        json.dump({m: [{k: float(v) for k, v in r.items()} for r in R[m]] for m in R}, open(f"/content/results_{name}.json", "w"))
    return R

def summarize(name, R):
    print(f"\n=== {name}: mean ± std over {len(R['central'])} seeds ===")
    for m in R:
        print(f"{m:13s} " + "  ".join(f"{k.upper()} {np.mean([r[k] for r in R[m]]):.4f}±{np.std([r[k] for r in R[m]], ddof=1) if len(R[m])>1 else 0:.4f}" for k in ("auc", "ap", "f1", "fpr")))
    if len(R["central"]) > 2:
        for a, b in (("fedavg", "local_shards"), ("fedavg", "central"), ("fedavg", "legacy_noise")):
            x = np.array([r["auc"] for r in R[a]]); y = np.array([r["auc"] for r in R[b]])
            t = stats.ttest_rel(x, y); w = stats.wilcoxon(x, y) if np.any(x != y) else None
            print(f"AUC {a} vs {b}: diff {np.mean(x-y):+.4f} | paired t p={t.pvalue:.4g}" + (f" | Wilcoxon p={w.pvalue:.4g}" if w else ""))

def run_dp_sweep(name, builder, seeds, zs=(0.5, 1.0, 2.0, 4.0), clip=1.0, rounds=15, K=5, protocol=("dirichlet", 0.5)):
    print(f"\n=== DP sweep {name} (client-level, clip C={clip}, delta=1e-5, {rounds} rounds, K={K}) ===")
    out = {}
    for z in zs:
        r = []
        for s in seeds:
            g_cpu = builder(s); gfull = to_dev(g_cpu)
            r.append(fed_train(g_cpu, s, gfull, K, rounds=rounds, protocol=protocol, mode="dp", clip=clip, z=z))
            del gfull, g_cpu; torch.cuda.empty_cache()
        out[z] = r
        print(f"z={z:<4} eps={eps_rdp(z, rounds):9.2f}  AUC {np.mean([x['auc'] for x in r]):.4f}  AP {np.mean([x['ap'] for x in r]):.4f}  (mean raw update norm {np.mean([x['mean_update_norm'] for x in r]):.2f})")
    return out



# builders per dataset (needs ps, ie, ef, ec, ee loaded first)
bld = {"paysim": lambda s: build_paysim(ps, s),
       "ieee":   lambda s: build_ieee(ie, s),
       "elliptic": lambda s: build_elliptic(ef, ec, ee, s)}

# ---- final patches used in the reported results ----
def partition(y, K, protocol, seed):
    rng = np.random.RandomState(seed + 1000)      # different stream from the train/val/test split
    n = len(y)
    if protocol[0] == "iid":
        return [np.sort(p) for p in np.array_split(rng.permutation(n), K)]
    alpha = protocol[1]; parts = [[] for _ in range(K)]
    for c in (0, 1):
        ic = rng.permutation(np.where(y == c)[0])
        p = rng.dirichlet([alpha] * K)
        cuts = (np.cumsum(p) * len(ic)).astype(int)[:-1]
        for k, chunk in enumerate(np.split(ic, cuts)): parts[k].extend(chunk.tolist())
    return [np.array(sorted(p), dtype=np.int64) for p in parts]

def class_weights(y_train):
    pos = int(y_train.sum()); neg = len(y_train) - pos
    if pos == 0 or neg == 0:
        return torch.ones(2, device=device)
    return torch.tensor([1.0, min(100.0, neg / pos)], device=device)
print("setup loaded")
