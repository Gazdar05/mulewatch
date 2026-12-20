"""Diagnosis of the Day 16 hard stop. TRAIN Sep 3-6 only; writes only to runs/ (gitignored); changes nothing.
1 are the labels really shuffled?  2 spread over 10 seeds and 10 untrained nets
3 is the excess explained by how busy an account is (labels permuted among equally busy accounts)?"""
import sys, json, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT/"src"), str(ROOT/"scripts")]
import numpy as np, pandas as pd, torch
import gnn_ablations as ga, train_gnn as tg
from mulewatch import features, gnn, metrics
cfg, setting = ga.base_config()
graphs, _ = tg.load_graphs(); tg.setup_gpu()
fit = [graphs[d] for d in tg.FIT_DAYS]; chk = graphs[tg.CHECK_DAY]
y = chk.y.numpy().astype(int); ids = chk.seed_index.numpy()
rows = features.load_features("train", **tg.SAVED, short_history=True)
r = rows[pd.to_datetime(rows["day"]) == pd.Timestamp(tg.CHECK_DAY)].set_index("node_id").loc[ids]
busy = (r["in_count"].fillna(0) + r["out_count"].fillna(0)).to_numpy(); ach = r["ach_share"].fillna(0).to_numpy()
strata = pd.Series(np.digitize(busy, [2,3,4,5,6,8,10,15,20,30,50,100])*10 + np.digitize(ach, [1e-9, .34, .67, .999]))
idx = [g.to_numpy() for g in strata.groupby(strata.to_numpy()).groups.values()]
base = y.mean(); print("base", base, "line", 2*base, "strata", len(idx))
print("plain columns on Sep 6:", {n: round(metrics.pr_auc(y, v),5) for n, v in (("transfers today", busy), ("ach share", ach), ("fewest transfers", -busy))})
def perm(s, n=200, within=True, seed=0):
    rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        p = y.copy()
        if within:
            for g in idx: p[g] = rng.permutation(y[g])
        else: p = rng.permutation(y)
        out.append(metrics.pr_auc(p, s))
    return out
def describe(kind, seed, s):
    w, a = perm(s), perm(s, within=False)
    row = dict(kind=kind, seed=seed, pr_auc=metrics.pr_auc(y, s), opposite=metrics.pr_auc(y, -s),
        corr_busy=pd.Series(s).corr(pd.Series(busy), method="spearman"), corr_ach=pd.Series(s).corr(pd.Series(ach), method="spearman"),
        within_mean=np.mean(w), within_lo=np.quantile(w,.025), within_hi=np.quantile(w,.975), p_within=(1+sum(x>=metrics.pr_auc(y,s) for x in w))/201,
        free_lo=np.quantile(a,.025), free_hi=np.quantile(a,.975))
    print({k:(round(float(v),5) if not isinstance(v,(str,int)) else v) for k,v in row.items()}, flush=True); return row
out = []
true = np.concatenate([g.y.numpy() for g in fit])
for s in range(10):
    c = gnn.with_settings(cfg, seed=s)
    sh = gnn.shuffled_graphs(fit, seed=s); ys = np.concatenate([g.y.numpy() for g in sh])
    print(f"seed {s}: positives {int(true.sum())}->{int(ys.sum())}, kept positive {int((true*ys).sum())} (expected by chance {true.sum()**2/len(true):.1f}), original labels untouched {bool((np.concatenate([g.y.numpy() for g in fit])==true).all())}")
    res = gnn.train(sh, c, epochs=setting["epochs"], device="cuda")
    out.append(describe("shuffled", s, gnn.score(res.model, chk, c, device="cuda")))
    pd.DataFrame(out).to_csv(ROOT/"runs/diag16.csv", index=False)
for s in range(10):
    torch.manual_seed(s); c = gnn.with_settings(cfg, seed=s)
    out.append(describe("untrained", s, gnn.score(gnn.build_model(c).to("cuda"), chk, c, device="cuda")))
pd.DataFrame(out).to_csv(ROOT/"runs/diag16.csv", index=False)
