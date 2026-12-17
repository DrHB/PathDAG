"""Differentiable MS/MS reconstruction & IsoCL hard-isomer diagnostic contrast + falsification losses."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from pathdag.chemistry import BIN_SCALE, NBINS

PREC_WIN = 3  # ±0.03 Da precursor window
LN4 = math.log(4.0)


def _segsum(x: torch.Tensor, seg: torch.Tensor, n: int) -> torch.Tensor:
    return torch.zeros(n, device=x.device, dtype=x.dtype).index_add(0, seg, x)


def _xlogx(x: torch.Tensor) -> torch.Tensor:
    return x * torch.log(x.clamp_min(1e-30))


def _entropy_weight(x: torch.Tensor, seg: torch.Tensor, n: int) -> torch.Tensor:
    """Li & Fiehn weighted-entropy transform: reweights I**(0.25 + 0.25*S) when spectral entropy S < 3."""
    x = x / _segsum(x, seg, n).clamp_min(1e-30).index_select(0, seg)
    S = -_segsum(_xlogx(x), seg, n)
    w = torch.where(S < 3.0, 0.25 + 0.25 * S, torch.ones_like(S)).index_select(0, seg)
    y = torch.where(x > 0, torch.exp(w * torch.log(x.clamp_min(1e-30))), torch.zeros_like(x))
    return y / _segsum(y, seg, n).clamp_min(1e-30).index_select(0, seg)


def spec_sim(
    out: torch.Tensor,
    rows: torch.Tensor,
    batch: dict[str, Any],
    prec_w: float = 0.20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable 0.01 Da sqrt(I) cosine similarity and Li & Fiehn spectral entropy similarity."""
    B, R, _ = out.shape
    dev, ns = out.device, int(batch["ns"])
    mz, it = out[..., 0], out[..., 1].float()
    bins = torch.floor(mz * BIN_SCALE).long() + 1
    ok = (it > 0) & (bins >= 0) & (bins < NBINS) & (torch.arange(R, device=dev)[None] < rows[:, None])
    flat = ok.reshape(-1).nonzero().squeeze(1)
    key = (torch.arange(B, device=dev)[:, None] * NBINS + bins).reshape(-1).index_select(0, flat)
    uk, inv = torch.unique(key, return_inverse=True)
    v = torch.zeros(len(uk), device=dev).scatter_reduce(0, inv, it.reshape(-1).index_select(0, flat), "amax", include_self=False)
    item = uk // NBINS
    mx = torch.zeros(B, device=dev).scatter_reduce(0, item, v, "amax", include_self=False).clamp_min(1e-12)
    k2, inv2 = torch.unique(batch["i2s"].index_select(0, item) * NBINS + uk % NBINS, return_inverse=True)
    p2 = torch.zeros(len(k2), device=dev).index_add(0, inv2, (v / mx.index_select(0, item)) ** 2).clamp_min(1e-24)
    sp = k2 // NBINS
    tkey, tval, tspec = batch["tkey"], batch["tval"], batch["tspec"]
    t2 = tval * tval
    if prec_w != 1.0:
        pb = batch["pbin"]
        p2 = p2 * torch.where((k2 % NBINS - pb.index_select(0, sp)).abs() <= PREC_WIN, prec_w, 1.0)
        t2 = t2 * torch.where((tkey % NBINS - pb.index_select(0, tspec)).abs() <= PREC_WIN, prec_w, 1.0)
    p = p2.sqrt()
    tv = t2.sqrt()
    pos = torch.searchsorted(tkey, k2).clamp_max(max(len(tkey) - 1, 0))
    hit = (tkey.index_select(0, pos) == k2).nonzero().squeeze(1)
    hs, hp = sp.index_select(0, hit), pos.index_select(0, hit)
    dot = _segsum(p.index_select(0, hit) * tv.index_select(0, hp), hs, ns)
    pn2 = _segsum(p2, sp, ns)
    tn = _segsum(t2, tspec, ns).sqrt()
    valid = (pn2 > 0) & (tn > 0)
    cos = torch.where(valid, dot / (torch.where(valid, pn2, torch.ones_like(pn2)).sqrt() * tn + 1e-22), torch.zeros_like(dot))
    a, c = _entropy_weight(p2, sp, ns), _entropy_weight(t2, tspec, ns)
    ah, ch = a.index_select(0, hit), c.index_select(0, hp)
    ent = _segsum(_xlogx(ah + ch) - _xlogx(ah) - _xlogx(ch), hs, ns) / LN4
    ent = torch.where(valid, ent, torch.zeros_like(ent))
    return cos, ent


def _safe_l2(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).sum(dim=1, keepdim=True) + eps)


def _extract_sparse_specs(out: torch.Tensor, rows: torch.Tensor, batch: dict[str, Any], prec_win: int = 150):
    B, R, _ = out.shape
    dev = out.device
    ns = int(batch["ns"])
    mz, it = out[..., 0], out[..., 1].float()
    bins = torch.floor(mz * BIN_SCALE).long() + 1
    ok = (it > 0) & (bins >= 0) & (bins < NBINS) & (torch.arange(R, device=dev)[None] < rows[:, None])
    flat = ok.reshape(-1).nonzero().squeeze(1)
    key = (torch.arange(B, device=dev)[:, None] * NBINS + bins).reshape(-1).index_select(0, flat)
    uk, inv = torch.unique(key, return_inverse=True)
    v = torch.zeros(len(uk), device=dev).scatter_reduce(0, inv, it.reshape(-1).index_select(0, flat), "amax", include_self=False)
    item = uk // NBINS
    mx = torch.zeros(B, device=dev).scatter_reduce(0, item, v, "amax", include_self=False).clamp_min(1e-6)
    k2, inv2 = torch.unique(batch["i2s"].index_select(0, item) * NBINS + uk % NBINS, return_inverse=True)
    p2 = torch.zeros(len(k2), device=dev).index_add(0, inv2, (v / mx.index_select(0, item)) ** 2)
    sp = k2 // NBINS
    pbin_k = k2 % NBINS

    pb = batch["pbin"]
    pm_keep = (pbin_k - pb.index_select(0, sp)).abs() > prec_win
    sp, pbin_k, p_sqrt = sp[pm_keep], pbin_k[pm_keep], (p2[pm_keep] + 1e-12).sqrt()

    tkey, tval, tspec = batch["tkey"], batch["tval"].float(), batch["tspec"]
    tbin_k = tkey % NBINS
    tm_keep = (tbin_k - pb.index_select(0, tspec)).abs() > prec_win
    return sp, pbin_k, p_sqrt, tspec[tm_keep], tbin_k[tm_keep], tval[tm_keep].clamp_min(0.0), ns


def _group_dense_norm(sp_idx, bins, vals, scale_div: int = 1, soft_splat: bool = False):
    if scale_div > 1:
        bins = bins // scale_div
    if soft_splat:
        sp_idx = torch.cat([sp_idx, sp_idx, sp_idx], dim=0)
        bins = torch.cat([(bins - 1).clamp_min(0), bins, bins + 1], dim=0)
        vals = torch.cat([0.25 * vals, 0.50 * vals, 0.25 * vals], dim=0)
    return sp_idx, bins, vals


def isocl_listwise_loss(
    out: torch.Tensor,
    rows: torch.Tensor,
    batch: dict[str, Any],
    n_real: int,
    grp_real: list[list[int]],
    grp_cands: list[list[int]],
    rng: np.random.Generator,
    apply_warp: bool = True,
    fal_w: float = 0.20,
    tau: float = 14.0,
    tau_diag: float = 10.0,
) -> tuple[torch.Tensor, float, float, float, float]:
    """Listwise same-formula hard-isomer diagnostic contrast + unobserved-peak falsification loss (L_fal)."""
    dev = out.device
    sp, pbin, p_sqrt, tspec, tbin, t_sqrt, ns = _extract_sparse_specs(out, rows, batch, prec_win=150)
    if len(sp) == 0 or len(tspec) == 0:
        return out.sum() * 0.0, 0.0, 0.0, 0.0, 0.0

    po = torch.argsort(sp)
    sp_s, pb_s, ps_s = sp[po], pbin[po], p_sqrt[po]
    p_ptr = np.r_[0, np.cumsum(torch.bincount(sp_s, minlength=ns).cpu().numpy())]

    to = torch.argsort(tspec)
    ts_s, tb_s, ts_val = tspec[to], tbin[to], t_sqrt[to].clamp_min(0.0)
    t_ptr = np.r_[0, np.cumsum(torch.bincount(ts_s, minlength=ns).cpu().numpy())]

    pbin_q = batch["pbin"].float()
    ce_list, diag_ce_list, loc_ce_list, mres_cos_list, fal_list, iso_mrr_list = [], [], [], [], [], []

    for real_ids, cand_ids in zip(grp_real, grp_cands):
        ok_real = [s for s in real_ids if (p_ptr[s + 1] > p_ptr[s]) and (t_ptr[s + 1] > t_ptr[s])]
        if not ok_real:
            continue
        dec_ids = [s for s in cand_ids[len(real_ids) :] if (p_ptr[s + 1] > p_ptr[s])]
        all_cands = ok_real + dec_ids
        Kr, Mc = len(ok_real), len(all_cands)
        if Mc < 2:
            continue

        do_w = apply_warp and (rng.random() < 0.65)
        gamma_g = float(rng.uniform(0.55, 1.65)) if do_w else 1.0
        tilt_g = float(rng.uniform(-0.40, 0.40)) if do_w else 0.0
        pmax_g = max(float(pbin_q[ok_real[0]].item()), 1000.0)

        p_li, p_lb, p_lv, t_li, t_lb, t_lv, fal_k = [], [], [], [], [], [], []
        p_cache_real = {}

        for loc_c, s in enumerate(all_cands):
            pa, pb_e = int(p_ptr[s]), int(p_ptr[s + 1])
            pb_raw, ps_raw = pb_s[pa:pb_e], ps_s[pa:pb_e]
            if len(ps_raw) > 96:
                tk_v, tk_i = torch.topk(ps_raw, k=96)
                pb_k, ps_k = pb_raw[tk_i], tk_v
            else:
                pb_k, ps_k = pb_raw, ps_raw
            pmx_k = ps_k.detach().amax().clamp_min(1e-6)
            m_sig = ps_k >= (0.02 * pmx_k)
            if m_sig.sum() >= 2:
                pb_k, ps_k = pb_k[m_sig], ps_k[m_sig]
            p_li.append(torch.full((len(pb_k),), loc_c, dtype=torch.long, device=dev))
            p_lb.append(pb_k)
            p_lv.append((ps_k + 1e-8).pow(0.60))
            if loc_c < Kr:
                p_cache_real[loc_c] = (pb_k, ps_k)

        for loc_r, s in enumerate(ok_real):
            ta, tb_e = int(t_ptr[s]), int(t_ptr[s + 1])
            tb_loc, ts_loc = tb_s[ta:tb_e], ts_val[ta:tb_e]
            if len(ts_loc) > 72:
                tk_t, tk_ti = torch.topk(ts_loc, k=72)
                tb_loc, ts_loc = tb_loc[tk_ti], tk_t
            tv_loc = (ts_loc + 1e-8).pow(0.60)

            if fal_w > 0.0:
                pb_k, ps_k = p_cache_real[loc_r]
                p_prob = ps_k.pow(2)
                p_pnorm = p_prob / (p_prob.sum() + 1e-8)
                diff_m = (pb_k[:, None] - tb_loc[None, :]).abs()
                min_d = diff_m.min(dim=1).values
                min_h1 = (diff_m - 101).abs().min(dim=1).values
                min_h2 = (diff_m - 202).abs().min(dim=1).values
                unobs = (min_d > 3) & (min_h1 > 4) & (min_h2 > 4)
                if unobs.any():
                    fal_k.append(F.relu(p_pnorm[unobs] - 0.005).sum())

            if do_w:
                tv_w = tv_loc.pow(gamma_g) * torch.exp(tilt_g * (tb_loc.float() - 0.5 * pmax_g) / pmax_g)
                if len(tb_loc) >= 5:
                    keep_m = torch.rand(len(tb_loc), device=dev) > 0.08
                    if keep_m.sum() >= 2:
                        tv_w = tv_w * keep_m.float()
            else:
                tv_w = tv_loc
            t_li.append(torch.full((len(tb_loc),), loc_r, dtype=torch.long, device=dev))
            t_lb.append(tb_loc)
            t_lv.append(tv_w)

        if fal_k:
            fal_list.append(torch.stack(fal_k).mean())

        pli, plb, plv = torch.cat(p_li), torch.cat(p_lb), torch.cat(p_lv)
        tli, tlb, tlv = torch.cat(t_li), torch.cat(t_lb), torch.cat(t_lv)

        def _sim_mat(scale_div: int, soft_splat: bool, return_all: bool = False):
            p_i, p_b, p_v = _group_dense_norm(pli, plb, plv, scale_div=scale_div, soft_splat=soft_splat)
            t_i, t_b, t_v = _group_dense_norm(tli, tlb, tlv, scale_div=scale_div, soft_splat=soft_splat)
            ub = torch.unique(torch.cat([p_b, t_b]))
            U = len(ub)
            P = torch.zeros((Mc, U), device=dev, dtype=torch.float32)
            Tm = torch.zeros((Kr, U), device=dev, dtype=torch.float32)
            P.index_put_((p_i, torch.searchsorted(ub, p_b)), p_v, accumulate=True)
            Tm.index_put_((t_i, torch.searchsorted(ub, t_b)), t_v, accumulate=True)
            Pn, Tn = _safe_l2(P, eps=1e-8), _safe_l2(Tm, eps=1e-8)
            S_qt = Tn @ Pn.T
            return (S_qt, Pn, Tn, P, Tm, ub) if return_all else (S_qt, Pn, Tn)

        S_fine, P_fn, T_fn, P_raw, T_raw, ub_fine = _sim_mat(1, True, return_all=True)
        S_ppm, _, _ = _sim_mat(5, False)
        S_comb = 0.65 * S_fine + 0.35 * S_ppm

        q_edges = torch.linspace(0.0, pmax_g, 5, device=dev)
        S_loc_acc = torch.zeros((Kr, Mc), device=dev, dtype=torch.float32)
        n_q_act = 0
        for qi_b in range(4):
            qm = (ub_fine.float() >= q_edges[qi_b]) & (ub_fine.float() < q_edges[qi_b + 1] + (1e6 if qi_b == 3 else 0.0))
            if qm.sum() >= 2:
                S_loc_acc = S_loc_acc + (_safe_l2(T_raw[:, qm], eps=1e-6) @ _safe_l2(P_raw[:, qm], eps=1e-6).T)
                n_q_act += 1
        S_loc = S_loc_acc / float(max(n_q_act, 1))

        P_bar = P_fn.mean(dim=0, keepdim=True)
        S_diag = _safe_l2(T_fn - P_bar, eps=1e-6) @ _safe_l2(P_fn - P_bar, eps=1e-6).T

        lbl = torch.arange(Kr, device=dev)
        l_row = F.cross_entropy(tau * S_comb, lbl)
        l_ce_g = (0.70 * l_row + 0.30 * F.cross_entropy(tau * S_comb[:, :Kr].T, lbl)) if Kr >= 2 else l_row
        ce_list.append(l_ce_g)
        diag_ce_list.append(F.cross_entropy(tau_diag * S_diag, lbl))
        loc_ce_list.append(F.cross_entropy(tau * S_loc, lbl))
        mres_cos_list.append(torch.diagonal(S_comb[:, :Kr]).mean())

        with torch.no_grad():
            diag_sc = torch.diagonal(S_comb[:, :Kr])[:, None]
            ranks = (S_comb > diag_sc).sum(dim=1) + 1
            iso_mrr_list.append(float((1.0 / ranks.float()).mean().item()))

    if not ce_list:
        return out.sum() * 0.0, 0.0, 0.0, 0.0, 0.0

    l_ce = torch.stack(ce_list).mean()
    l_dce = torch.stack(diag_ce_list).mean()
    l_loc = torch.stack(loc_ce_list).mean()
    m_cos = torch.stack(mres_cos_list).mean()
    l_fal = torch.stack(fal_list).mean() if fal_list else (out.sum() * 0.0)
    total_cl = 0.50 * l_ce + 0.30 * l_dce + 0.20 * l_loc + 0.45 * (1.0 - m_cos) + float(fal_w) * l_fal
    return total_cl, float(l_ce.item()), float(m_cos.item()), float(l_fal.item()), float(np.mean(iso_mrr_list))
