"""Test-time candidate scoring: five-energy CEMix reranking, ±2H hydrogen-shift overlap, and subformula log-likelihood."""
from __future__ import annotations

import hashlib
import math

import numpy as np

from pathdag.chemistry import BIN_SCALE, NBINS, UPPER_MZ

CE_GRID_DEFAULT = [12.0, 24.0, 38.0, 55.0, 75.0]
LN4 = math.log(4.0)


def parse_observed_spectrum(mzs: np.ndarray | str, intensities: np.ndarray | str) -> tuple:
    """Parse observed MS/MS peaks into pre-indexed arrays for fast physics scoring."""
    mz = np.fromstring(mzs, sep=",", dtype=np.float64) if isinstance(mzs, str) else np.asarray(mzs, dtype=np.float64)
    it = np.fromstring(intensities, sep=",", dtype=np.float64) if isinstance(intensities, str) else np.asarray(intensities, dtype=np.float64)
    keep = (it > 0) & (mz > 0) & (mz < UPPER_MZ)
    mz, it = mz[keep], it[keep]
    if len(mz) == 0:
        zi, zf = np.zeros(0, np.int64), np.zeros(0, np.float64)
        return zi, zf, 0.0, zf, zf, zf, zi, zf, 0.0, zf

    b = np.floor(mz * BIN_SCALE).astype(np.int64) + 1
    ok = (b >= 0) & (b < NBINS)
    b, mz, it = b[ok], mz[ok], it[ok]
    ub, inv = np.unique(b, return_inverse=True)
    v = np.zeros(len(ub), dtype=np.float64)
    np.maximum.at(v, inv, it)
    vmax = v.max()
    sv = np.sqrt(v / vmax) if vmax > 0 else np.zeros_like(v)
    snorm = float(np.linalg.norm(sv))
    ssum = float(sv.sum())
    sprob = sv / ssum if ssum > 0 else np.zeros_like(sv)
    lin_p = v / max(float(v.sum()), 1e-12)

    cb = ub // 5
    ucb, cinv = np.unique(cb, return_inverse=True)
    cv = np.zeros(len(ucb), dtype=np.float64)
    np.maximum.at(cv, cinv, sv)
    cnorm = float(np.linalg.norm(cv))

    if len(mz) > 64:
        top_i = np.argpartition(it, -64)[-64:]
        mz_e, it_e = mz[top_i], it[top_i]
    else:
        mz_e, it_e = mz, it
    o_m = np.argsort(mz_e)
    mz_e = mz_e[o_m]
    it_e = np.sqrt(it_e[o_m] / max(float(it_e.max()), 1e-12))
    return ub, sv, snorm, sprob, mz_e, lin_p, ucb, cv, cnorm, it_e


def score_spectrum_pair(
    pred: tuple | None,
    obs: tuple,
    need_sim_metrics: bool = True,
) -> tuple[float, float, float, float, float, float]:
    """Compute (cos_001, ent_sqrt, cos_005, js_sim, ot_2h, sf_ll) between predicted and observed spectra."""
    if pred is None or len(pred[0]) == 0 or len(obs[0]) == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, -6.0
    pb = pred[0]
    pv = pred[1].astype(np.float64)
    p_norm, p_sum = float(np.linalg.norm(pv)), float(pv.sum())
    if p_norm <= 0.0 or p_sum <= 0.0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, -6.0

    qb, qv, qn, qprob, q_mz_e, q_lin_p, q_ucb, q_cv, q_cnorm, q_sv_e = obs
    _, ip, iq = np.intersect1d(pb, qb, assume_unique=True, return_indices=True)
    if len(ip) > 0:
        cos_001 = float(np.dot(pv[ip], qv[iq]) / (p_norm * qn + 1e-22))
        pp, qq = pv[ip] / p_sum, qprob[iq]
        pq = pp + qq
        ent_sqrt = max(0.0, min(1.0, float(np.sum(pq * np.log(pq) - pp * np.log(pp) - qq * np.log(qq)) / LN4)))
        if need_sim_metrics:
            p_lin = pv * pv
            pl, ql = p_lin[ip] / max(float(p_lin.sum()), 1e-22), q_lin_p[iq]
            pql = pl + ql
            js_sim = max(0.0, min(1.0, float(np.sum(pql * np.log(pql) - pl * np.log(pl) - ql * np.log(ql)) / LN4)))
        else:
            js_sim = 0.0
    else:
        cos_001, ent_sqrt, js_sim = 0.0, 0.0, 0.0

    if need_sim_metrics:
        upcb, cinv = np.unique(pb // 5, return_inverse=True)
        pcv = np.zeros(len(upcb), dtype=np.float64)
        np.maximum.at(pcv, cinv, pv)
        _, cip, ciq = np.intersect1d(upcb, q_ucb, assume_unique=True, return_indices=True)
        cos_005 = float(np.dot(pcv[cip], q_cv[ciq]) / (float(np.linalg.norm(pcv)) * q_cnorm + 1e-22)) if len(cip) > 0 else 0.0
    else:
        cos_005 = 0.0

    p30, q30 = np.power(pv, 0.60), np.power(qv, 0.60)
    p30_n, q30_n = float(np.linalg.norm(p30)) + 1e-12, float(np.linalg.norm(q30)) + 1e-12
    ot_acc = float(np.dot(p30[ip], q30[iq])) if len(ip) > 0 else 0.0
    if len(pb) > 128:
        ti_ot = np.argpartition(pv, -128)[-128:]
        pb_ot, p30_ot = pb[ti_ot], p30[ti_ot]
    else:
        pb_ot, p30_ot = pb, p30
    qb_s = qb // 3
    for shift_bins, sw in ((-101, 0.45), (101, 0.45), (-202, 0.20), (202, 0.20)):
        _, sip, siq = np.intersect1d((pb_ot + shift_bins) // 3, qb_s, assume_unique=False, return_indices=True)
        if len(sip) > 0:
            ot_acc += sw * float(np.dot(p30_ot[sip], q30[siq]))
    ot_2h = float(ot_acc / (p30_n * q30_n))

    if len(pred) >= 4:
        pmz_s = pred[2].astype(np.float64)
        ppr_s = pred[3].astype(np.float64) ** 2
        ppr_s /= max(float(ppr_s.sum()), 1e-12)
        if len(pmz_s) > 1 and not bool(np.all(pmz_s[:-1] <= pmz_s[1:])):
            po = np.argsort(pmz_s)
            pmz_s, ppr_s = pmz_s[po], ppr_s[po]
    else:
        pmz_s = (pb.astype(np.float64) - 0.5) / BIN_SCALE
        ppr_s = (pv * pv) / max(float((pv * pv).sum()), 1e-12)

    if len(q_mz_e) > 0 and len(pmz_s) > 0:
        idx_r = np.searchsorted(pmz_s, q_mz_e)
        idx_l = np.clip(idx_r - 1, 0, len(pmz_s) - 1)
        idx_r = np.clip(idx_r, 0, len(pmz_s) - 1)
        dl, dr = np.abs(q_mz_e - pmz_s[idx_l]), np.abs(q_mz_e - pmz_s[idx_r])
        best_i = np.where(dl <= dr, idx_l, idx_r)
        best_d = np.minimum(dl, dr)
        tol = np.maximum(0.0015 if len(pred) >= 4 else 0.006, 12e-6 * q_mz_e)
        p_hit = ppr_s[best_i] * np.exp(-0.5 * (best_d / tol) ** 2) + 1e-4
        w_q = q_sv_e / max(float(q_sv_e.sum()), 1e-12)
        sf_ll = float(np.sum(w_q * np.log(p_hit)))
    else:
        sf_ll = -6.0

    return cos_001, ent_sqrt, cos_005, js_sim, ot_2h, sf_ll


def cemix_simplex(
    preds_multi_ce: list[list[tuple | None]],
    obs: tuple,
    temp: float = 12.0,
    top_k_fit: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Query-shared parameter-free energy-simplex calibration (CEMix).

    Fits energy mixture weights alpha* in Delta^E across the candidate pool without instrument/CE metadata
    and returns `(scores_per_candidate, alpha_star)`.
    """
    C = len(preds_multi_ce)
    E = len(preds_multi_ce[0]) if C > 0 else 5
    M = np.zeros((C, E), dtype=np.float64)
    for ci in range(C):
        for ei in range(E):
            _, ent, _, _, ot, _ = score_spectrum_pair(preds_multi_ce[ci][ei], obs, need_sim_metrics=False)
            M[ci, ei] = 0.70 * ent + 0.30 * ot
    tk = min(top_k_fit, C)
    if tk > 0:
        col_top = np.sort(M, axis=0)[-tk:].mean(axis=0)
        z = (col_top - col_top.max()) * temp
        alpha = np.exp(z)
        alpha /= max(float(alpha.sum()), 1e-12)
    else:
        alpha = np.full(E, 1.0 / E)
    return (M @ alpha).astype(np.float32), alpha


cemix_ot_simplex = cemix_simplex


def rank_candidates_sha(
    scores: np.ndarray,
    cands: list[str],
    cand_ik14s: list[str],
    true_ik14: str,
    true_smiles: str,
    query_id: str,
) -> tuple[int, str]:
    """Deterministic SHA-256 hash tie-broken ranking returning (1-based rank of truth, top-1 SMILES)."""
    order = sorted(
        range(len(cands)),
        key=lambda i: (float(scores[i]), hashlib.sha256(f"{query_id}|{cands[i]}".encode()).hexdigest()),
        reverse=True,
    )
    top1 = cands[order[0]] if order else ""
    for r0, idx in enumerate(order):
        if cand_ik14s[idx] == true_ik14 or cands[idx] == true_smiles:
            return r0 + 1, top1
    return 999999, top1
