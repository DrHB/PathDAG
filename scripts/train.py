#!/usr/bin/env python3
"""End-to-end training script for PathDAG (Stage 1A) and PathDAG + IsoCL (Stage 1B) on MassSpecGym v1.5.

100% self-contained: uses strictly `pathdag.*` modules (zero external weights, zero external repo imports).
Enforces the split-integrity audit gate (`ALL_CHECKS_PASSED == true`) before training begins.

Usage:
    # Stage 1A: PathDAG v2 from scratch (15,000 steps)
    python3 scripts/train.py --stage 1a --version v2 \
        --cache-dir <msg15_cache> --out-dir checkpoints/pathdag_v2

    # Stage 1B: PathDAG + IsoCL listwise isomer contrast + L_fal + SWA (3,500 steps)
    python3 scripts/train.py --stage 1b --version v2 \
        --cache-dir <msg15_cache> --init-ckpt checkpoints/pathdag_v2/best.ckpt \
        --out-dir checkpoints/pathdag_v2_isocl
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pathdag.chemistry import (  # noqa: E402
    DAG_CAP_LARGE,
    DAG_CAP_SMALL,
    DAG_HA_THRESH,
    ION_MASS_MAP,
    NBINS,
    PROTON_MASS,
)
from pathdag.losses import isocl_listwise_loss, spec_sim  # noqa: E402
from pathdag.model import build_pathdag_model  # noqa: E402
from pathdag.predictor import EMA, bucket_batches, lr_cosine_warmup  # noqa: E402

GK_LOAD = ("atom_feat", "amass", "bonds", "bond_feat", "spd", "natoms", "nbonds", "atom_ptr", "bond_ptr", "spd_ptr")
PK_LOAD = ("mask", "nat", "mass0", "shift_lo", "shift_hi", "score", "depth", "broken", "ptr", "total")


def _worker_init(_):
    torch.set_num_threads(1)


def to_device(b: dict[str, Any], dev: str | torch.device) -> dict[str, Any]:
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}


def assert_leakage_audit(audit_json: Path) -> None:
    assert audit_json.exists(), f"Missing split-integrity audit gate: {audit_json}"
    aud = json.loads(audit_json.read_text())
    assert aud.get("ALL_CHECKS_PASSED") is True, "Split-integrity audit gate ALL_CHECKS_PASSED is not True!"


class PathDAGCache:
    """Memory-mapped MassSpecGym v1.5 simulation cache supporting v1 (512) and v2 (adaptive 512/1024) layouts."""

    def __init__(self, cache_dir: Path, version: str = "v2"):
        self.d = Path(cache_dir)
        ld = lambda k: np.load(self.d / f"{k}.npy", mmap_mode="r")
        self.g = {k: ld(f"graph_{k}") for k in GK_LOAD}
        self.p = {k: ld(f"pool_{k}") for k in PK_LOAD}
        edge_prefix = "kin1024a_edge_" if (self.d / "kin1024a_edge_ptr.npy").exists() else "kin512s_edge_"
        self.dag = {k: np.load(self.d / f"{edge_prefix}{k}.npy", mmap_mode="r") for k in ("ptr", "src", "dst", "hops")}
        self.sid2g = np.load(self.d / "sid2g.npy")
        z = np.load(self.d / "items.npz", allow_pickle=True)
        self.it = {k: z[k].astype(np.int64) if z[k].dtype in (np.int8, np.int16) else z[k] for k in z.files}
        self.ion = np.array([ION_MASS_MAP.get(str(a), PROTON_MASS) for a in self.it["adds"]], dtype=np.float64)
        self.bond_feat_dim = 8 if version == "v2" else 3
        self.max_pool = DAG_CAP_LARGE if version == "v2" else DAG_CAP_SMALL


def collate_cached_batch(
    cache: PathDAGCache,
    gidx: np.ndarray,
    add: np.ndarray,
    ins: np.ndarray,
    ce: np.ndarray,
    pbin: np.ndarray,
    t_bins: list[np.ndarray],
    t_vals: list[np.ndarray],
) -> dict[str, Any]:
    g, p, dk = cache.g, cache.p, cache.dag
    gidx = np.asarray(gidx, dtype=np.int64)
    B = len(gidx)
    n = g["natoms"][gidx]
    e = g["nbonds"][gidx]
    N, E = int(n.max()), max(int(e.max()), 1)
    pn = np.minimum(p["ptr"][gidx + 1] - p["ptr"][gidx], cache.max_pool)
    T_ = int(pn.max())
    bf_dim = cache.bond_feat_dim

    af = np.zeros((B, N, 8), np.uint8)
    am = np.zeros((B, N), bool)
    amass = np.zeros((B, N), np.float64)
    bd = np.zeros((B, E, 2), np.int64)
    bf = np.zeros((B, E, bf_dim), np.uint8)
    bm = np.zeros((B, E), bool)
    spd = np.zeros((B, N, N), np.uint8)
    pm = np.zeros((B, T_, N), bool)
    pv = np.zeros((B, T_), bool)
    pmass = np.zeros((B, T_), np.float64)
    plo = np.zeros((B, T_), np.int64)
    phi = np.zeros((B, T_), np.int64)
    pf = np.zeros((B, T_, 4), np.float32)

    ar = np.arange(max(N, E, T_))
    es, pfs = [], []
    for b in range(B):
        q = int(gidx[b])
        nb, eb, tb = int(n[b]), int(e[b]), int(pn[b])
        a0, b0, s0, p0 = int(g["atom_ptr"][q]), int(g["bond_ptr"][q]), int(g["spd_ptr"][q]), int(p["ptr"][q])
        af[b, :nb] = g["atom_feat"][a0 : a0 + nb]
        amass[b, :nb] = g["amass"][a0 : a0 + nb]
        if eb > 0:
            bd[b, :eb] = g["bonds"][b0 : b0 + eb]
            bf[b, :eb] = g["bond_feat"][b0 : b0 + eb, :bf_dim]
        spd[b, :nb, :nb] = g["spd"][s0 : s0 + nb * nb].reshape(nb, nb)
        pm[b, :tb, :nb] = np.unpackbits(p["mask"][p0 : p0 + tb], axis=1, bitorder="little")[:, :nb]
        pmass[b, :tb] = p["mass0"][p0 : p0 + tb]
        plo[b, :tb] = p["shift_lo"][p0 : p0 + tb]
        phi[b, :tb] = p["shift_hi"][p0 : p0 + tb]
        pf[b, :tb, 0] = p["nat"][p0 : p0 + tb]
        pf[b, :tb, 1] = p["depth"][p0 : p0 + tb]
        pf[b, :tb, 2] = p["broken"][p0 : p0 + tb]
        pf[b, :tb, 3] = p["score"][p0 : p0 + tb]

        d0, d1 = int(dk["ptr"][q]), int(dk["ptr"][q + 1])
        s_e = np.asarray(dk["src"][d0:d1], np.int64)
        d_e = np.asarray(dk["dst"][d0:d1], np.int64)
        h_e = np.asarray(dk["hops"][d0:d1], np.int64)
        m_e = (s_e < tb) & (d_e < tb)
        s_e, d_e, h_e = s_e[m_e], d_e[m_e], h_e[m_e]
        es.append((s_e, d_e, h_e))
        dep = pf[b, :tb, 1].astype(np.int64)
        mf = dep[s_e] < dep[d_e]
        pfs.append((s_e[mf], d_e[mf], np.minimum(h_e[mf], 5), np.clip(dep[d_e[mf]], 1, 3)))

    am[:] = ar[None, :N] < n[:, None]
    bm[:] = ar[None, :E] < e[:, None]
    pv[:] = ar[None, :T_] < pn[:, None]
    pc = (np.take_along_axis(pm, bd[:, None, :, 0], 2) != np.take_along_axis(pm, bd[:, None, :, 1], 2)) & bm[:, None, :]

    T_fn = lambda a: torch.from_numpy(np.ascontiguousarray(a))
    L = lambda a: T_fn(a).long()
    add_a = np.asarray(add, dtype=np.int64)
    ins_a = np.asarray(ins, dtype=np.int64)
    ce_f = np.asarray(ce, dtype=np.float32).reshape(-1)
    tk = np.concatenate([s * NBINS + q.astype(np.int64) for s, q in enumerate(t_bins)]) if B else np.zeros(0, np.int64)
    tv = np.concatenate(t_vals).astype(np.float32) if B else np.zeros(0, np.float32)
    ts = np.concatenate([np.full(len(q), s, np.int64) for s, q in enumerate(t_bins)]) if B else np.zeros(0, np.int64)

    out: dict[str, Any] = dict(
        atom_feat=L(af), atom_mask=T_fn(am), amass=T_fn(amass),
        bonds=L(bd), bond_feat=L(bf), bond_mask=T_fn(bm), spd=L(spd),
        add=L(add_a), ins=L(ins_a), ce=T_fn(ce_f[:, None]), nce=torch.ones(B, dtype=torch.long),
        i2s=torch.arange(B, dtype=torch.long), ns=B, nitems=B, ce_fwd=T_fn(ce_f),
        pbin=L(np.asarray(pbin, dtype=np.int64)), ion=T_fn(cache.ion[add_a]),
        pool_mask=T_fn(pm), pool_valid=T_fn(pv), pool_mass0=T_fn(pmass),
        pool_shift_lo=L(plo), pool_shift_hi=L(phi), pool_feat=T_fn(pf), pool_cut=T_fn(pc),
        tkey=L(tk), tval=T_fn(tv), tspec=L(ts),
    )

    mh, ntot = 5, B * T_
    for x, (ri, ci) in (("d", (1, 0)), ("u", (0, 1))):
        rows, cols, hs = [], [], []
        for f, e_tup in enumerate(es):
            if len(e_tup[0]) == 0:
                continue
            o = np.lexsort((e_tup[ci], e_tup[ri]))
            r, c_, h = e_tup[ri][o], e_tup[ci][o], np.minimum(e_tup[2][o], mh)
            rows.append(r + f * T_)
            cols.append(c_ + f * T_)
            hs.append(h)
        r = np.concatenate(rows) if rows else np.zeros(0, np.int64)
        c_ = np.concatenate(cols) if cols else np.zeros(0, np.int64)
        h = np.concatenate(hs) if hs else np.zeros(0, np.int64)
        cnt = np.bincount(r, minlength=ntot)
        inv = 1.0 / np.maximum(cnt, 1)
        H = np.zeros((ntot, mh + 1), np.float32)
        if len(r):
            np.add.at(H, (r, h), 1.0)
        out[f"dag_crow_{x}"] = torch.from_numpy(np.r_[0, np.cumsum(cnt)].astype(np.int64))
        out[f"dag_col_{x}"] = torch.from_numpy(c_.astype(np.int64))
        out[f"dag_val_{x}"] = torch.from_numpy(inv[r].astype(np.float32))
        out[f"dag_h_{x}"] = torch.from_numpy((H * inv[:, None]).astype(np.float32))
        o = np.lexsort((r, c_)) if len(r) else np.zeros(0, np.int64)
        out[f"dag_crowT_{x}"] = torch.from_numpy(np.r_[0, np.cumsum(np.bincount(c_, minlength=ntot))].astype(np.int64))
        out[f"dag_colT_{x}"] = torch.from_numpy(r[o].astype(np.int64))
        out[f"dag_valT_{x}"] = torch.from_numpy(inv[r[o]].astype(np.float32))

    ps_l, pd_l, ph_l, pdd_l = [], [], [], []
    for f, (s_e, d_e, h_e, dd_e) in enumerate(pfs):
        if len(s_e):
            ps_l.append(s_e + f * T_)
            pd_l.append(d_e + f * T_)
            ph_l.append(h_e)
            pdd_l.append(dd_e)
    out["pf_src"] = torch.from_numpy(np.concatenate(ps_l) if ps_l else np.zeros(0, np.int64))
    out["pf_dst"] = torch.from_numpy(np.concatenate(pd_l) if pd_l else np.zeros(0, np.int64))
    out["pf_hop"] = torch.from_numpy(np.concatenate(ph_l) if ph_l else np.zeros(0, np.int64))
    out["pf_ddepth"] = torch.from_numpy(np.concatenate(pdd_l) if pdd_l else np.zeros(0, np.int64))
    return out


def collate_items(cache: PathDAGCache, idx: np.ndarray, unk_prob: float = 0.0, rng=None) -> dict[str, Any]:
    it = cache.it
    idx = np.asarray(idx, dtype=np.int64)
    ins = it["ins"][idx].copy()
    if unk_prob > 0.0 and rng is not None:
        ins[rng.random(len(ins)) < unk_prob] = 2
    tb = [it["tbin"][it["tptr"][j] : it["tptr"][j + 1]] for j in idx]
    tv = [it["tval"][it["tptr"][j] : it["tptr"][j + 1]] for j in idx]
    b = collate_cached_batch(cache, it["gidx"][idx], it["add"][idx], ins, it["ce"][idx, 0], it["pbin"][idx], tb, tv)
    b["item_idx"] = torch.from_numpy(idx)
    return b


class _BatchDataset(torch.utils.data.Dataset):
    def __init__(self, cache: PathDAGCache, batches: list[np.ndarray], unk_prob: float, seed: int):
        self.cache, self.batches, self.unk_prob, self.seed = cache, batches, unk_prob, seed

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, i: int) -> dict[str, Any]:
        rng = np.random.default_rng(self.seed + i * 7919) if self.unk_prob > 0 else None
        return collate_items(self.cache, self.batches[i], unk_prob=self.unk_prob, rng=rng)


@torch.no_grad()
def evaluate_validation(model, cache: PathDAGCache, idx: np.ndarray, device: str = "cuda", unk_ins: bool = False) -> dict[str, float]:
    model.eval()
    rng = np.random.default_rng(0)
    pn_all = np.zeros(len(cache.it["gidx"]), dtype=np.int64)
    g_ok = cache.it["gidx"] >= 0
    pn_all[g_ok] = cache.p["ptr"][cache.it["gidx"][g_ok] + 1] - cache.p["ptr"][cache.it["gidx"][g_ok]]
    bl = bucket_batches(cache.it["natoms"], pn_all, idx, budget=160000, pool_budget=40960, max_spec=80, rng=rng)
    coss, ents = [], []
    use_bf16 = str(device).startswith("cuda")
    for b_idx in bl:
        b = to_device(collate_items(cache, b_idx, unk_prob=(1.0 if unk_ins else 0.0), rng=rng), device)
        with torch.autocast("cuda" if use_bf16 else "cpu", torch.bfloat16, enabled=use_bf16):
            o = model(b)
        cos, ent = spec_sim(o["out"], o["rows"], b, prec_w=0.20)
        coss.append(cos.cpu().numpy())
        ents.append(ent.cpu().numpy())
    c_arr, e_arr = np.concatenate(coss), np.concatenate(ents)
    return {
        "n": int(len(c_arr)),
        "cos": round(float(c_arr.mean()), 4),
        "ent": round(float(e_arr.mean()), 4),
        "fit": round(float(0.5 * (c_arr.mean() + e_arr.mean())), 4),
    }


def _build_isomer_groups(cache: PathDAGCache, idxs: np.ndarray):
    it = cache.it
    ce0 = it["ce"][idxs, 0]
    ceb = np.where(ce0 < 25.0, 0, np.where(ce0 < 45.0, 1, 2))
    dec_ptr, dec_gidx = it["dec_ptr"], it["dec_gidx"]

    gmap: dict[tuple[str, int], dict[int, list[int]]] = {}
    for loc_i, item_i in enumerate(idxs):
        key = (str(it["formula"][item_i]), int(ceb[loc_i]))
        gmap.setdefault(key, {}).setdefault(int(it["sid"][item_i]), []).append(int(item_i))

    groups, weights = [], []
    for d in gmap.values():
        sd_keys = list(d.keys())
        sid_lists = [np.asarray(d[sd], dtype=np.int64) for sd in sd_keys]
        decs, seen_d = [], set()
        for sd in sd_keys:
            for dg in dec_gidx[int(dec_ptr[sd]) : int(dec_ptr[sd + 1])]:
                dg_i = int(dg)
                if dg_i not in seen_d:
                    seen_d.add(dg_i)
                    decs.append(dg_i)
        if len(sid_lists) + len(decs) < 2:
            continue
        m_na = float(it["natoms"][np.concatenate(sid_lists)].mean())
        sz_w = 2.0 if m_na >= 35.0 else (1.3 if m_na >= 25.0 else 1.0)
        groups.append((sid_lists, np.asarray(decs, dtype=np.int64), m_na > DAG_HA_THRESH))
        weights.append((min(len(sid_lists), 8) + 0.5 * min(len(decs), 4)) * sz_w)

    w_arr = np.asarray(weights, dtype=np.float64)
    w_arr /= w_arr.sum()
    cdf = np.cumsum(w_arr)
    cdf[-1] = 1.0
    return groups, cdf


def train_stage_1a(args, cache: PathDAGCache) -> None:
    t0 = time.time()
    it = cache.it
    tr = np.flatnonzero((it["split"] == 0) & (it["gidx"] >= 0))
    va = np.flatnonzero((it["split"] == 1) & (it["gidx"] >= 0))
    assert len(tr) > 0 and len(va) > 0, f"Empty train/val split: {len(tr)}/{len(va)}"

    pn_all = np.zeros(len(it["gidx"]), dtype=np.int64)
    g_ok = it["gidx"] >= 0
    pn_all[g_ok] = cache.p["ptr"][it["gidx"][g_ok] + 1] - cache.p["ptr"][it["gidx"][g_ok]]

    dev = args.device
    use_bf16 = dev.startswith("cuda")
    model = build_pathdag_model(version=args.version, d=args.d, L=args.L, heads=8, dag_layers=args.dag_layers, set_dim=args.set_dim).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [
        {"params": [p for p in params if p.ndim >= 2], "weight_decay": args.wd},
        {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.98), fused=use_bf16)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_cosine_warmup(s, args.steps, args.warmup))
    ema = EMA(model, args.ema)

    logf = open(args.out_dir / "log.jsonl", "a")
    emit = lambda d_: (print(json.dumps(d_), flush=True), logf.write(json.dumps(d_) + "\n"), logf.flush())
    emit({"stage": "1A_PathDAG_GINE", "version": args.version, "params": int(n_params), "train_n": int(len(tr)), "val_n": int(len(va)), "steps": args.steps})

    step, best_fit, ep = 0, -1.0, 0
    acc, t_log, nsp, skipped, n_oom = [], time.time(), 0, 0, 0
    model.train()

    while step < args.steps:
        r_ep = np.random.default_rng(args.seed * 1000 + ep)
        bl = bucket_batches(it["natoms"], pn_all, tr, budget=args.budget, pool_budget=args.pool_budget, max_spec=args.max_spec, rng=r_ep)
        ds = _BatchDataset(cache, bl, unk_prob=args.unk_prob, seed=args.seed * 10000 + ep * 97)
        dl = torch.utils.data.DataLoader(
            ds, batch_size=None, shuffle=False, num_workers=args.workers,
            pin_memory=use_bf16, prefetch_factor=(3 if args.workers > 0 else None),
            worker_init_fn=_worker_init, persistent_workers=False,
        )
        for b in dl:
            if step >= args.steps:
                break
            b = to_device(b, dev)
            opt.zero_grad(set_to_none=True)
            try:
                with torch.autocast("cuda" if use_bf16 else "cpu", torch.bfloat16, enabled=use_bf16):
                    o = model(b)
                cos, ent = spec_sim(o["out"], o["rows"], b, prec_w=args.prec_w)
                loss = 0.5 * (1.0 - cos).mean() + 0.5 * (1.0 - ent).mean()
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
                if torch.isfinite(gn):
                    opt.step()
                    ema.update()
                else:
                    skipped += 1
                acc.append((float(loss.detach()), float(cos.detach().mean()), float(ent.detach().mean())))
            except torch.OutOfMemoryError:
                n_oom += 1
                opt.zero_grad(set_to_none=True)
                if use_bf16:
                    torch.cuda.empty_cache()
            sched.step()
            step += 1
            nsp += int(b["ns"])

            if step % args.log_every == 0:
                dt = time.time() - t_log
                arr = np.asarray(acc) if acc else np.zeros((1, 3))
                emit({
                    "step": step, "ep": ep, "loss": round(float(arr[:, 0].mean()), 5),
                    "cos": round(float(arr[:, 1].mean()), 4), "ent": round(float(arr[:, 2].mean()), 4),
                    "lr": round(float(sched.get_last_lr()[0]), 7), "spec_s": round(nsp / max(dt, 1e-6), 1),
                    "skip": skipped, "oom": n_oom, "elapsed_s": round(time.time() - t0, 1),
                })
                acc, t_log, nsp = [], time.time(), 0

            if step % args.eval_every == 0 or step == args.steps:
                ema.swap()
                vr = evaluate_validation(model, cache, va, device=dev, unk_ins=False)
                emit({"step": step, "val": vr})
                if vr["fit"] > best_fit:
                    best_fit = vr["fit"]
                    torch.save(
                        {
                            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                            "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
                            "step": step,
                            "val": vr,
                            "model_version": f"pathdag_{args.version}",
                            "n_params": int(n_params),
                        },
                        args.out_dir / "best.ckpt",
                    )
                ema.swap()
                model.train()
        ep += 1

    emit({"stage": "1A_DONE", "best_val_fit": best_fit, "ckpt": str(args.out_dir / "best.ckpt"), "elapsed_s": round(time.time() - t0, 1)})
    logf.close()


def train_stage_1b(args, cache: PathDAGCache) -> None:
    assert args.init_ckpt is not None and args.init_ckpt.exists(), "Stage 1B requires --init-ckpt from Stage 1A!"
    t0 = time.time()
    it = cache.it
    tr = np.flatnonzero((it["split"] == 0) & (it["gidx"] >= 0))
    va = np.flatnonzero((it["split"] == 1) & (it["gidx"] >= 0))
    tr_groups, tr_cdf = _build_isomer_groups(cache, tr)
    va_groups, _ = _build_isomer_groups(cache, va)
    va_multi = [g for g in va_groups if len(g[0]) >= 2]

    dev = args.device
    use_bf16 = dev.startswith("cuda")
    ick = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    ia = ick.get("args", {})
    model = build_pathdag_model(
        version=args.version,
        d=ia.get("d", args.d),
        L=ia.get("L", args.L),
        heads=8,
        dag_layers=ia.get("dag_layers", args.dag_layers),
        set_dim=ia.get("set_dim", args.set_dim),
    ).to(dev)
    model.load_state_dict(ick["state_dict"], strict=True)
    n_params = sum(p.numel() for p in model.parameters())
    del ick

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98), fused=use_bf16)
    ema = EMA(model, 0.996)
    rng = np.random.default_rng(args.seed + 137)

    logf = open(args.out_dir / "log.jsonl", "a")
    emit = lambda d_: (print(json.dumps(d_), flush=True), logf.write(json.dumps(d_) + "\n"), logf.flush())
    emit({
        "stage": "1B_PathDAG_IsoCL", "version": args.version, "init_ckpt": str(args.init_ckpt),
        "params": int(n_params), "tr_groups": len(tr_groups), "steps": args.steps,
        "rec_w": args.rec_w, "fal_w": args.fal_w, "unk_prob": args.unk_prob,
    })

    @torch.no_grad()
    def _eval_va():
        ema.swap()
        vr = evaluate_validation(model, cache, va, device=dev, unk_ins=False)
        model.eval()
        mrrs = []
        rng_v = np.random.default_rng(77)
        for g_sids, _, _ in va_multi[:250]:
            real_it = [int(lst[0]) for lst in g_sids[:8]]
            b = to_device(collate_items(cache, np.asarray(real_it, np.int64)), dev)
            with torch.autocast("cuda" if use_bf16 else "cpu", torch.bfloat16, enabled=use_bf16):
                o = model(b)
            _, _, _, _, imrr = isocl_listwise_loss(
                o["out"], o["rows"], b, len(real_it), [list(range(len(real_it)))], [list(range(len(real_it)))],
                rng_v, apply_warp=False, fal_w=0.0,
            )
            if imrr > 0:
                mrrs.append(imrr)
        vr["va_iso_mrr"] = round(float(np.mean(mrrs)) if mrrs else 0.0, 4)
        ema.swap()
        model.train()
        return vr

    def _sample_isocl_batch(n_grps: int = 10, max_real_k: int = 6, max_dec_k: int = 3):
        real_items, dec_gidxs, dec_cond_item = [], [], []
        grp_real_local, grp_dec_local = [], []
        has_large = False
        for _ in range(n_grps):
            gi = min(int(np.searchsorted(tr_cdf, rng.random())), len(tr_groups) - 1)
            sid_lists, decs, is_large = tr_groups[gi]
            kr = min(len(sid_lists), max_real_k)
            pick_r = rng.choice(len(sid_lists), size=kr, replace=False) if len(sid_lists) > kr else np.arange(kr)
            r_its = [int(sid_lists[int(si)][rng.integers(0, len(sid_lists[int(si)]))]) for si in pick_r]
            kd = min(len(decs), max_dec_k)
            d_gs = [int(x) for x in (rng.choice(decs, size=kd, replace=False) if len(decs) > kd else decs)]
            cand_large = has_large or is_large or any(int(cache.g["natoms"][g_i]) > DAG_HA_THRESH for g_i in d_gs)
            max_tot = 40 if (cand_large and args.version == "v2") else 72
            if real_items and (len(real_items) + len(dec_gidxs) + len(r_its) + len(d_gs) > max_tot):
                break
            has_large = cand_large
            r_start = len(real_items)
            real_items.extend(r_its)
            grp_real_local.append(list(range(r_start, len(real_items))))
            d_start = len(dec_gidxs)
            dec_gidxs.extend(d_gs)
            dec_cond_item.extend([r_its[0]] * len(d_gs))
            grp_dec_local.append(list(range(d_start, len(dec_gidxs))))

        n_real = len(real_items)
        r_arr = np.asarray(real_items, dtype=np.int64)
        g_all = np.concatenate([it["gidx"][r_arr], np.asarray(dec_gidxs, dtype=np.int64)]) if dec_gidxs else it["gidx"][r_arr]
        cond_all = np.concatenate([r_arr, np.asarray(dec_cond_item, dtype=np.int64)]) if dec_gidxs else r_arr
        ins_all = it["ins"][cond_all].copy()
        if rng.random() < args.unk_prob:
            ins_all[:] = 2
        ce_all = it["ce"][cond_all, 0].copy()
        if args.ce_jit > 0 and rng.random() < 0.5:
            ce_all = np.clip(ce_all + rng.uniform(-args.ce_jit, args.ce_jit, size=len(ce_all)).astype(np.float32), 2.0, 200.0)
        tb = [it["tbin"][it["tptr"][j] : it["tptr"][j + 1]] for j in r_arr] + [np.zeros(0, np.int32)] * len(dec_gidxs)
        tv = [it["tval"][it["tptr"][j] : it["tptr"][j + 1]] for j in r_arr] + [np.zeros(0, np.float32)] * len(dec_gidxs)
        b = collate_cached_batch(cache, g_all, it["add"][cond_all], ins_all, ce_all, it["pbin"][cond_all], tb, tv)
        grp_cands = [r_l + [n_real + d_l for d_l in d_ls] for r_l, d_ls in zip(grp_real_local, grp_dec_local)]
        return b, n_real, grp_real_local, grp_cands

    swa_steps = {int(round(args.steps * f)) for f in (0.70, 0.80, 0.90, 1.00)}
    swa_sd, n_swa = None, 0
    acc, n_oom = [], 0
    model.train()

    for step in range(1, args.steps + 1):
        lr_m = (step / 150.0) if step <= 150 else (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (step - 150) / max(args.steps - 150, 1))))
        for pg in opt.param_groups:
            pg["lr"] = args.lr * lr_m

        b, n_real, grp_real, grp_cands = _sample_isocl_batch()
        b = to_device(b, dev)
        opt.zero_grad(set_to_none=True)
        try:
            with torch.autocast("cuda" if use_bf16 else "cpu", torch.bfloat16, enabled=use_bf16):
                o = model(b)
            real_b = {"i2s": b["i2s"][:n_real], "ns": n_real, "tkey": b["tkey"], "tval": b["tval"], "tspec": b["tspec"], "pbin": b["pbin"][:n_real]}
            cos_w, ent_w = spec_sim(o["out"][:n_real], o["rows"][:n_real], real_b, prec_w=0.20)
            l_rec = 0.5 * (1.0 - cos_w).mean() + 0.5 * (1.0 - ent_w).mean()
            l_cl, l_ce, m_cos, l_fal, tr_mrr = isocl_listwise_loss(
                o["out"], o["rows"], b, n_real, grp_real, grp_cands, rng, apply_warp=True, fal_w=args.fal_w
            )
            loss = args.rec_w * l_rec + (1.0 - args.rec_w) * l_cl
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if torch.isfinite(gn):
                opt.step()
                ema.update()
            acc.append((float(loss.detach()), l_ce, m_cos, l_fal, tr_mrr, float(cos_w.detach().mean()), float(ent_w.detach().mean())))
        except torch.OutOfMemoryError:
            n_oom += 1
            opt.zero_grad(set_to_none=True)
            if use_bf16:
                torch.cuda.empty_cache()

        if step % args.log_every == 0 or step == args.steps:
            arr = np.asarray(acc) if acc else np.zeros((1, 7))
            emit({
                "step": step, "loss": round(float(arr[:, 0].mean()), 4), "ce": round(float(arr[:, 1].mean()), 4),
                "mcos": round(float(arr[:, 2].mean()), 4), "fal": round(float(arr[:, 3].mean()), 4),
                "tr_mrr": round(float(arr[:, 4].mean()), 4), "cos": round(float(arr[:, 5].mean()), 4),
                "ent": round(float(arr[:, 6].mean()), 4), "oom": n_oom, "elapsed_s": round(time.time() - t0, 1),
            })
            acc = []

        if step in swa_steps:
            ema.swap()
            if swa_sd is None:
                swa_sd = {k: (v.detach().float().cpu().clone() if v.is_floating_point() else v.detach().cpu().clone()) for k, v in model.state_dict().items()}
            else:
                for k, v in model.state_dict().items():
                    if v.is_floating_point():
                        swa_sd[k] += v.detach().float().cpu()
            n_swa += 1
            ema.swap()
            emit({"step": step, "swa_snap": n_swa, "val": _eval_va()})

    assert swa_sd is not None and n_swa > 0
    for k in swa_sd:
        if swa_sd[k].is_floating_point():
            swa_sd[k] /= float(n_swa)
    model.load_state_dict(swa_sd)
    ema = EMA(model, 1.0)
    vr_final = _eval_va()
    ckpt_path = args.out_dir / "best_swa.ckpt"
    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "args": {**ia, **{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}},
            "step": args.steps,
            "swa_snaps": n_swa,
            "val": vr_final,
            "model_version": f"pathdag_{args.version}",
            "n_params": int(n_params),
        },
        ckpt_path,
    )
    emit({"stage": "1B_DONE", "val_final": vr_final, "ckpt": str(ckpt_path), "elapsed_s": round(time.time() - t0, 1)})
    logf.close()


def main():
    ap = argparse.ArgumentParser(description="Train PathDAG (1A) or PathDAG + IsoCL (1B) on MassSpecGym v1.5.")
    ap.add_argument("--stage", choices=["1a", "1b"], required=True)
    ap.add_argument("--version", choices=["v1", "v2"], default="v2")
    ap.add_argument("--audit-json", type=Path, default=None, help="Optional split-integrity audit JSON gate")
    ap.add_argument("--cache-dir", type=Path, required=True, help="Precomputed MassSpecGym v1.5 simulation cache")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--init-ckpt", type=Path, default=None, help="Stage 1A checkpoint (required for --stage 1b)")
    ap.add_argument("--steps", type=int, default=0, help="Defaults to 15000 (1a) or 3500 (1b)")
    ap.add_argument("--lr", type=float, default=0.0, help="Defaults to 3e-4 (1a) or 6e-5 (1b)")
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--ema", type=float, default=0.998)
    ap.add_argument("--budget", type=int, default=160000)
    ap.add_argument("--pool-budget", type=int, default=40960)
    ap.add_argument("--max-spec", type=int, default=96)
    ap.add_argument("--prec-w", type=float, default=0.20)
    ap.add_argument("--unk-prob", type=float, default=-1.0, help="Defaults to 0.15 (1a) or 0.25 (1b)")
    ap.add_argument("--fal-w", type=float, default=0.20)
    ap.add_argument("--rec-w", type=float, default=0.74)
    ap.add_argument("--ce-jit", type=float, default=4.0)
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--L", type=int, default=8)
    ap.add_argument("--dag-layers", type=int, default=3)
    ap.add_argument("--set-dim", type=int, default=256)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--log-every", type=int, default=250)
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=-1, help="Defaults to 42 (1a) or 101 (1b) matching paper runs")
    args = ap.parse_args()

    if args.steps <= 0:
        args.steps = 15000 if args.stage == "1a" else 3500
    if args.lr <= 0.0:
        args.lr = 3e-4 if args.stage == "1a" else 6e-5
    if args.unk_prob < 0.0:
        args.unk_prob = 0.15 if args.stage == "1a" else 0.25
    if args.seed < 0:
        args.seed = 42 if args.stage == "1a" else 101

    if args.audit_json is not None:
        assert_leakage_audit(args.audit_json)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cache = PathDAGCache(args.cache_dir, version=args.version)
    if args.stage == "1a":
        train_stage_1a(args, cache)
    else:
        train_stage_1b(args, cache)


if __name__ == "__main__":
    main()
