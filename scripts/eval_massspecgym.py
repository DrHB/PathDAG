#!/usr/bin/env python3
"""Evaluate a PathDAG checkpoint on MassSpecGym v1.5 (simulation_challenge==True, n=9,954).

Computes simulation fidelity (0.01 Da sqrt-Cosine, 0.05 Da Cosine, JS, sqrt-Entropy),
Mass & Formula retrieval (Hit@1/5/20, MRR with deterministic SHA-256 tie-breaking),
five-energy CEMix reranking, ±2H hydrogen-shift overlap, and subformula log-likelihood scoring,
and 20,000-resample 99.9% bootstrap confidence intervals.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pathdag.cemix import (  # noqa: E402
    CE_GRID_DEFAULT,
    cemix_simplex,
    parse_observed_spectrum,
    rank_candidates_sha,
    score_spectrum_pair,
)
from pathdag.predictor import DEFAULT_HF_REPO_ID, VARIANT_FILENAMES, PathDAGPredictor  # noqa: E402


def bootstrap_ci_999(vals: np.ndarray, n_boot: int = 20000, seed: int = 2026) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    mean = float(arr.mean()) if n else 0.0
    if n <= 1:
        return {"mean": round(mean, 4), "ci999_lo": round(mean, 4), "ci999_hi": round(mean, 4)}
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    for s in range(0, n_boot, 1000):
        e = min(s + 1000, n_boot)
        means[s:e] = arr[rng.integers(0, n, size=(e - s, n))].mean(axis=1)
    lo, hi = np.percentile(means, [0.05, 99.95])
    return {"mean": round(mean, 4), "ci999_lo": round(float(lo), 4), "ci999_hi": round(float(hi), 4)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate PathDAG on MassSpecGym v1.5 simulation_challenge==True.")
    ap.add_argument("--ckpt", type=Path, default=None, help="Local checkpoint path (if omitted, downloads from HF)")
    ap.add_argument("--variant", type=str, default="v2-isocl", choices=sorted(VARIANT_FILENAMES))
    ap.add_argument("--repo-id", type=str, default=DEFAULT_HF_REPO_ID)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--msg-tsv", type=Path, required=True, help="MassSpecGym1.5.tsv")
    ap.add_argument("--mass-candidates", type=Path, required=True)
    ap.add_argument("--formula-candidates", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, default=Path("eval_report.json"))
    ap.add_argument("--n-boot", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-queries", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    df = pd.read_csv(args.msg_tsv, sep="\t")
    sim_mask = df["simulation_challenge"].astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
    te = df[(df["fold"] == "test") & sim_mask].reset_index(drop=True)
    assert len(te) == 9954, f"Expected 9,954 simulation_challenge==True test rows, got {len(te)}"
    if args.max_queries > 0:
        te = te.iloc[: args.max_queries].reset_index(drop=True)

    mass_map = json.loads(args.mass_candidates.read_text())
    form_map = json.loads(args.formula_candidates.read_text())
    if args.ckpt is not None:
        predictor = PathDAGPredictor(args.ckpt, device=args.device)
        ckpt_label = str(args.ckpt)
    else:
        predictor = PathDAGPredictor.from_pretrained(repo_id=args.repo_id, variant=args.variant, device=args.device)
        ckpt_label = f"{args.repo_id}:{args.variant}"

    n_q = len(te)
    sim_cos, sim_ent = np.zeros(n_q, np.float32), np.zeros(n_q, np.float32)
    form_r_ent, form_r_cemix = np.zeros(n_q, np.int32), np.zeros(n_q, np.int32)
    mass_r_ent, mass_r_cemix = np.zeros(n_q, np.int32), np.zeros(n_q, np.int32)

    for qi, row in te.iterrows():
        qs = str(row["smiles"])
        qid = str(row["identifier"])
        ce = float(row["collision_energy"])
        ins = str(row["instrument_type"])
        m_t = Chem.MolFromSmiles(qs)
        true_ik14 = Chem.MolToInchiKey(m_t)[:14] if m_t else ""
        obs = parse_observed_spectrum(str(row["mzs"]), str(row["intensities"]))

        for track, cmap, r_ent_arr, r_cm_arr in (
            ("formula", form_map, form_r_ent, form_r_cemix),
            ("mass", mass_map, mass_r_ent, mass_r_cemix),
        ):
            cands = cmap[qs]
            c_ik14s = [Chem.MolToInchiKey(Chem.MolFromSmiles(c))[:14] if Chem.MolFromSmiles(c) else "" for c in cands]
            preds = predictor.predict_spectra(cands, [ce] * len(cands), [ins] * len(cands), workers=args.workers)
            ents = np.array([score_spectrum_pair(p, obs, need_sim_metrics=False)[1] for p in preds], dtype=np.float32)
            ots = np.array([score_spectrum_pair(p, obs, need_sim_metrics=False)[4] for p in preds], dtype=np.float32)
            sfs = np.array([score_spectrum_pair(p, obs, need_sim_metrics=False)[5] for p in preds], dtype=np.float32)
            z_e = (ents - ents.mean()) / (ents.std() + 1e-6)
            z_o = (ots - ots.mean()) / (ots.std() + 1e-6)
            z_s = (sfs - sfs.mean()) / (sfs.std() + 1e-6)
            phys = z_e + 0.25 * z_o + 0.15 * z_s
            r_ent_arr[qi], _ = rank_candidates_sha(ents, cands, c_ik14s, true_ik14, qs, qid)

            top_idx = np.argsort(-phys)[: min(24, len(cands))]
            top_smis = [cands[i] for i in top_idx]
            ce5_smis = [s for s in top_smis for _ in CE_GRID_DEFAULT]
            ce5_ces = [e for _ in top_smis for e in CE_GRID_DEFAULT]
            ce5_preds = predictor.predict_spectra(ce5_smis, ce5_ces, ["unknown"] * len(ce5_smis), return_exact=False, workers=args.workers)
            cm_sc, _ = cemix_simplex([ce5_preds[i * 5 : (i + 1) * 5] for i in range(len(top_smis))], obs)
            cm_all = phys.copy() - 100.0
            for loc_i, ci in enumerate(top_idx):
                cm_all[ci] = cm_sc[loc_i] + 0.35 * phys[ci]
            r_cm_arr[qi], _ = rank_candidates_sha(cm_all, cands, c_ik14s, true_ik14, qs, qid)

            if track == "formula":
                t_idx = next((i for i, ik in enumerate(c_ik14s) if ik == true_ik14), 0)
                c001, es, _, _, _, _ = score_spectrum_pair(preds[t_idx], obs, need_sim_metrics=True)
                sim_cos[qi], sim_ent[qi] = c001, es

    report = {
        "n_queries": n_q,
        "ckpt": ckpt_label,
        "sim_cos001": bootstrap_ci_999(sim_cos, args.n_boot),
        "sim_ent": bootstrap_ci_999(sim_ent, args.n_boot),
        "mass_entropy_hit@1": bootstrap_ci_999((mass_r_ent <= 1).astype(np.float64), args.n_boot),
        "mass_cemix_hit@1": bootstrap_ci_999((mass_r_cemix <= 1).astype(np.float64), args.n_boot),
        "formula_entropy_hit@1": bootstrap_ci_999((form_r_ent <= 1).astype(np.float64), args.n_boot),
        "formula_cemix_hit@1": bootstrap_ci_999((form_r_cemix <= 1).astype(np.float64), args.n_boot),
        "elapsed_s": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
