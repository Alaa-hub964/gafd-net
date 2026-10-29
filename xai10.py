from scipy.stats import spearmanr

def fed_train(g_cpu, seed, gfull, K=5, rounds=15, E=10, protocol=("dirichlet", 0.5),
              mode="fedavg", clip=1.0, z=0.0, sigma=0.005, lr=1e-3, return_model=False):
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
            deltas.append(d); del m
        avg = torch.stack(deltas).mean(0)
        if mode == "dp" and z > 0: avg = avg + torch.randn_like(avg) * z * clip / len(clients)
        gvec = gvec + avg; v2p(gvec.clone(), gm.parameters())
        va = roc_auc_score(gfull["y"][gfull["mask"]["val"]].cpu().numpy(),
                           predict(gm, gfull)[gfull["mask"]["val"]].cpu().numpy())
        if va > best: best, best_vec = va, gvec.clone()
    v2p(best_vec.clone(), gm.parameters())
    res = eval_split(gm, gfull, "test"); res["mean_update_norm"] = float(np.mean(norms))
    del clients; torch.cuda.empty_cache(); gc.collect()
    return (res, gm) if return_model else res

@torch.no_grad()
def xai_model(model, g, n_nodes=100, kmax=10, noise=0.05, seed=0):
    """Counterfactuals for correctly detected fraud nodes of one trained model.
    Edge mode: remove incoming edges (greedy) until the prediction drops below 0.5.
    Feature mode: zero features (greedy by single-feature drop) until it drops below 0.5.
    Exact for this one-layer encoder (a node's output depends only on its own input and its in-neighbours)."""
    model.eval(); enc = model.encoder
    h = {t: enc.input_proj[t](x) for t, x in g["x"].items()}
    inc = [(s, e[0], e[1]) for (s, _, d), e in g["ei"].items() if d == "transaction" and s in h]
    p_all = predict(model, g)
    cand = (g["mask"]["test"] & (g["y"] == 1) & (p_all >= 0.5)).nonzero(as_tuple=True)[0]
    gen = torch.Generator().manual_seed(seed)
    idx = cand[torch.randperm(len(cand), generator=gen)[:n_nodes].to(cand.device)]
    Fd = g["x"]["transaction"].shape[1]; ar = torch.arange(Fd, device=device)
    def prob(hn, agg):
        upd = enc.update_proj["transaction"](torch.cat([hn, agg.expand(hn.shape[0], -1)], -1))
        return torch.softmax(model.classifier(enc.out_proj["transaction"](upd + hn)), -1)[:, 1]
    imp = torch.zeros(Fd, device=device)
    fe = ff = 0; spE, faE, spF, faF, jac = [], [], [], [], []
    for n in idx.tolist():
        x0 = g["x"]["transaction"][n]; hn0 = h["transaction"][n:n + 1]
        msgs = [enc.msg_proj[s](h[s][src[dst == n]]) for s, src, dst in inc]
        msgs = torch.cat(msgs, 0) if msgs else torch.zeros(0, hn0.shape[1], device=device)
        cnt = msgs.shape[0]; agg_sum = msgs.sum(0, keepdim=True); agg = agg_sum / max(cnt, 1)
        base = prob(hn0, agg).item()
        # edge mode
        if cnt > 0:
            dE = base - prob(hn0.expand(cnt, -1), (agg_sum - msgs) / max(cnt - 1, 1))
            ordE = torch.argsort(dE, descending=True)[:kmax]
            ks = torch.arange(1, len(ordE) + 1, device=device).unsqueeze(1)
            aggk = (agg_sum - torch.cumsum(msgs[ordE], 0)) / (cnt - ks).clamp(min=1)
            pk = prob(hn0.expand(len(ordE), -1), aggk)
            hit = (pk < 0.5).nonzero(as_tuple=True)[0]
            if len(hit): fe += 1; spE.append(hit[0].item() + 1); faE.append(base - pk[hit[0]].item())
        # feature mode: all single-feature zeroings in one batch
        xb = x0.repeat(Fd, 1); xb[ar, ar] = 0.0
        drop = base - prob(enc.input_proj["transaction"](xb), agg); imp += drop.clamp(min=0)
        xc = x0.clone()
        for j, f in enumerate(torch.argsort(drop, descending=True)[:kmax].tolist(), 1):
            xc[f] = 0.0
            pc = prob(enc.input_proj["transaction"](xc[None]), agg).item()
            if pc < 0.5: ff += 1; spF.append(j); faF.append(base - pc); break
        # robustness of the top-5 features to small input noise
        xn = x0 + noise * torch.randn_like(x0)
        xbn = xn.repeat(Fd, 1); xbn[ar, ar] = 0.0
        dn = prob(enc.input_proj["transaction"](xn[None]), agg).item() - prob(enc.input_proj["transaction"](xbn), agg)
        a_, b_ = set(torch.topk(drop, 5).indices.tolist()), set(torch.topk(dn, 5).indices.tolist())
        jac.append(len(a_ & b_) / len(a_ | b_))
    n_ = max(len(idx), 1); m_ = lambda v: float(np.mean(v)) if v else float("nan")
    return {"n": len(idx), "flip_edge": fe / n_, "flip_feat": ff / n_,
            "sparsity_edge": m_(spE), "sparsity_feat": m_(spF),
            "faith_edge": m_(faE), "faith_feat": m_(faF),
            "robust_jaccard": float(np.mean(jac)), "imp": (imp / n_).cpu().numpy()}


import itertools, json
NS = 10
XR10 = {}
for name in ("elliptic", "paysim", "ieee"):
    XR10[name] = []
    for s in range(NS):
        g_cpu = bld[name](s); gfull = to_dev(g_cpu)
        _, gm = fed_train(g_cpu, s, gfull, mode="fedavg", return_model=True)
        r = xai_model(gm, gfull, seed=s); XR10[name].append(r)
        print(f"{name:9s} seed {s}: n={r['n']} edge-flip {r['flip_edge']:.0%} feature-flip {r['flip_feat']:.0%} (k={r['sparsity_feat']:.2f}, faith {r['faith_feat']:.3f}) robust {r['robust_jaccard']:.2f}", flush=True)
        del gfull, g_cpu, gm; torch.cuda.empty_cache()
    json.dump({n: [{k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in r.items()} for r in L] for n, L in XR10.items()},
              open("/content/results_xai10.json", "w"))

print("\n===== SUMMARY (mean ± std over %d seeds) =====" % NS)
for name, L in XR10.items():
    print("\n" + name)
    for k in ["n", "flip_edge", "flip_feat", "sparsity_edge", "sparsity_feat", "faith_edge", "faith_feat", "robust_jaccard"]:
        a = np.array([r[k] for r in L], float)
        print(f"  {k:15s} {np.nanmean(a):.3f} ± {np.nanstd(a, ddof=1):.3f}   (seeds with a value: {int(np.sum(~np.isnan(a)))})")
    imps = [np.asarray(r["imp"], float) for r in L]
    rho, ov = [], []
    for i, j in itertools.combinations(range(len(imps)), 2):
        rho.append(spearmanr(imps[i], imps[j])[0])
        ov.append(len(set(np.argsort(-imps[i])[:10]) & set(np.argsort(-imps[j])[:10])) / 10)
    print(f"  stability: Spearman {np.mean(rho):.3f} ± {np.std(rho, ddof=1):.3f} | top-10 overlap {np.mean(ov):.3f} ± {np.std(ov, ddof=1):.3f} ({len(rho)} pairs)")
