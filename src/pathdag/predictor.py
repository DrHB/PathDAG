"""Batch collation, bucketing, EMA, learning-rate schedule, and standalone PathDAGPredictor."""
from __future__ import annotations

import contextlib
import math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from pathdag.chemistry import (
    BIN_SCALE,
    DAG_CAP_LARGE,
    DAG_HA_THRESH,
    ION_MASS_MAP,
    NBINS,
    UPPER_MZ,
    featurize_molecule,
)
from pathdag.model import build_pathdag_model

DEFAULT_HF_REPO_ID = "Asimo/PathDAG"
VARIANT_FILENAMES: dict[str, str] = {
    "v2": "pathdag_v2.pt",
    "v2-isocl": "pathdag_v2_isocl.pt",
}


class EMA:
    """Exponential moving average of model weights with in-place swap for evaluation."""

    def __init__(self, model: nn.Module, decay: float):
        self.m = model
        self.d = decay
        self.e = [p.detach().clone() for p in model.parameters()]

    @torch.no_grad()
    def update(self):
        for e, p in zip(self.e, self.m.parameters()):
            e.mul_(self.d).add_(p.detach(), alpha=1.0 - self.d)

    @torch.no_grad()
    def swap(self):
        for e, p in zip(self.e, self.m.parameters()):
            t = p.data.clone()
            p.data.copy_(e)
            e.copy_(t)


def lr_cosine_warmup(step: int, total: int, warmup: int, floor: float = 0.1) -> float:
    if step < warmup:
        return (step + 1) / max(warmup, 1)
    r = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * r))


def bucket_batches(
    n_atoms: np.ndarray,
    pool_n: np.ndarray,
    idx: np.ndarray,
    budget: int = 160000,
    pool_budget: int = 40960,
    max_spec: int = 96,
    rng: np.random.Generator | None = None,
    chunk: int = 8192,
) -> list[np.ndarray]:
    """VRAM-safe adaptive bucketing separating <=35 HA (cap 512) from >35 HA (cap 1024)."""
    if rng is None:
        rng = np.random.default_rng(0)
    out = []
    n_atoms, pool_n = n_atoms.astype(np.int64), pool_n.astype(np.int64)
    idx = rng.permutation(idx)
    for c in range(0, len(idx), chunk):
        part = idx[c : c + chunk]
        order = np.lexsort((pool_n[part], n_atoms[part], (n_atoms[part] > DAG_HA_THRESH).astype(np.int64)))
        part = part[order]
        s = 0
        while s < len(part):
            e, cur_na, cur_pn = s, 0, 0
            while e < len(part) and (e - s) < max_spec:
                na_e, pn_e = int(n_atoms[part[e]]), int(pool_n[part[e]])
                if e > s and (na_e > DAG_HA_THRESH) != (int(n_atoms[part[s]]) > DAG_HA_THRESH):
                    break
                n_max, p_max, cnt = max(cur_na, na_e), max(cur_pn, pn_e), e - s + 1
                if e > s and (cnt * n_max * n_max > budget or cnt * p_max > pool_budget):
                    break
                cur_na, cur_pn = n_max, p_max
                e += 1
            e = max(e, s + 1)
            out.append(part[s:e])
            s = e
    return [out[i] for i in rng.permutation(len(out))]


def collate_pathdag(
    feats: list[dict[str, Any]],
    ces: list[float],
    ins_ids: list[int],
    max_pool: int = DAG_CAP_LARGE,
    bond_feat_dim: int = 8,
) -> dict[str, Any]:
    """Collate list of featurized molecules into PathDAG sparse-CSR batch tensors."""
    B = len(feats)
    n = np.array([len(f["atom_feat"]) for f in feats], dtype=np.int32)
    e = np.array([len(f["bonds"]) for f in feats], dtype=np.int32)
    pn = np.array([min(len(f["pool"]["nat"]), max_pool) for f in feats], dtype=np.int32)
    N, E, T_ = int(n.max()), max(int(e.max()), 1), int(pn.max())

    af = np.zeros((B, N, 8), np.uint8)
    am = np.zeros((B, N), bool)
    amass = np.zeros((B, N), np.float64)
    bd = np.zeros((B, E, 2), np.int64)
    bf = np.zeros((B, E, bond_feat_dim), np.uint8)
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
    for b, f in enumerate(feats):
        nb, eb, tb = int(n[b]), int(e[b]), int(pn[b])
        af[b, :nb] = f["atom_feat"]
        amass[b, :nb] = f["amass"]
        if eb > 0:
            bd[b, :eb] = f["bonds"]
            bf[b, :eb] = f["bond_feat"][:, :bond_feat_dim]
        spd[b, :nb, :nb] = f["spd"].reshape(nb, nb)
        pl = f["pool"]
        pm[b, :tb, :nb] = np.unpackbits(pl["mask"][:tb], axis=1, bitorder="little")[:, :nb]
        pmass[b, :tb] = pl["mass0"][:tb]
        plo[b, :tb] = pl["shift_lo"][:tb]
        phi[b, :tb] = pl["shift_hi"][:tb]
        pf[b, :tb, 0] = pl["nat"][:tb]
        pf[b, :tb, 1] = pl["depth"][:tb]
        pf[b, :tb, 2] = pl["broken"][:tb]
        pf[b, :tb, 3] = pl["score"][:tb]

        s_e = f["edge_src"].astype(np.int64)
        d_e = f["edge_dst"].astype(np.int64)
        h_e = f["edge_hops"].astype(np.int64)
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
    ce_f = np.asarray(ces, dtype=np.float32)
    out: dict[str, Any] = dict(
        atom_feat=L(af), atom_mask=T_fn(am), amass=T_fn(amass),
        bonds=L(bd), bond_feat=L(bf), bond_mask=T_fn(bm), spd=L(spd),
        add=torch.zeros(B, dtype=torch.long), ins=L(np.asarray(ins_ids, dtype=np.int64)),
        ce=T_fn(ce_f[:, None]), nce=torch.ones(B, dtype=torch.long),
        i2s=torch.arange(B, dtype=torch.long), ns=B, nitems=B, ce_fwd=T_fn(ce_f),
        ion=T_fn(np.full(B, ION_MASS_MAP["[M+H]+"], dtype=np.float64)),
        pool_mask=T_fn(pm), pool_valid=T_fn(pv), pool_mass0=T_fn(pmass),
        pool_shift_lo=L(plo), pool_shift_hi=L(phi), pool_feat=T_fn(pf), pool_cut=T_fn(pc),
    )

    mh, ntot = 5, B * T_
    for x, (ri, ci) in (("d", (1, 0)), ("u", (0, 1))):
        rows, cols, hs = [], [], []
        for f_i, e_tup in enumerate(es):
            if len(e_tup[0]) == 0:
                continue
            o = np.lexsort((e_tup[ci], e_tup[ri]))
            r, c_, h = e_tup[ri][o], e_tup[ci][o], np.minimum(e_tup[2][o], mh)
            rows.append(r + f_i * T_)
            cols.append(c_ + f_i * T_)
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
    for f_i, (s_e, d_e, h_e, dd_e) in enumerate(pfs):
        if len(s_e):
            ps_l.append(s_e + f_i * T_)
            pd_l.append(d_e + f_i * T_)
            ph_l.append(h_e)
            pdd_l.append(dd_e)
    out["pf_src"] = torch.from_numpy(np.concatenate(ps_l) if ps_l else np.zeros(0, np.int64))
    out["pf_dst"] = torch.from_numpy(np.concatenate(pd_l) if pd_l else np.zeros(0, np.int64))
    out["pf_hop"] = torch.from_numpy(np.concatenate(ph_l) if ph_l else np.zeros(0, np.int64))
    out["pf_ddepth"] = torch.from_numpy(np.concatenate(pdd_l) if pdd_l else np.zeros(0, np.int64))
    return out


def _feat_chunk_worker(smis: list[str]) -> list[dict[str, Any] | None]:
    return [featurize_molecule(s) for s in smis]


class PathDAGPredictor:
    """Standalone forward MS/MS spectrum simulator for SMILES queries."""

    INS_MAP = {"Orbitrap": 0, "QTOF": 1, "unknown": 2}

    def __init__(self, ckpt_path: str | Path, device: str | None = None):
        if device is None or device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ck.get("config") or ck.get("args") or {}
        model_ver = ck.get("model_version") or cfg.get("model_version", "pathdag_v2")
        version = "v2" if model_ver == "pathdag_v2" else "v1"
        self.config = dict(cfg)
        self.adduct_vocab = tuple(ck.get("adduct_vocab") or cfg.get("adduct_vocab") or ("[M+H]+",))
        self.instrument_vocab = tuple(ck.get("instrument_vocab") or cfg.get("instrument_vocab") or ("Orbitrap", "QTOF", "unknown"))
        self.bond_feat_dim = int(cfg.get("bond_feat_dim", 8 if version == "v2" else 3))
        self.max_pool = int(cfg.get("dag_cap_large", DAG_CAP_LARGE if version == "v2" else 512))
        self.model = build_pathdag_model(
            version=version,
            d=int(cfg.get("d", 384)),
            L=int(cfg.get("L", 8)),
            heads=int(cfg.get("heads", 8)),
            dag_layers=int(cfg.get("dag_layers", 3)),
            set_dim=int(cfg.get("set_dim", 256)),
        ).to(device)
        self.model.load_state_dict(ck["state_dict"], strict=True)
        self.model.eval()
        self.device = torch.device(device)

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = DEFAULT_HF_REPO_ID,
        variant: str = "v2-isocl",
        device: str | None = None,
        revision: str | None = None,
        token: str | bool | None = None,
        cache_dir: str | Path | None = None,
    ) -> PathDAGPredictor:
        """Download stripped inference weights from HuggingFace Hub and instantiate a predictor."""
        if variant not in VARIANT_FILENAMES:
            raise ValueError(f"Unknown variant {variant!r}; expected one of {sorted(VARIANT_FILENAMES)}")
        from huggingface_hub import hf_hub_download

        ckpt_path = hf_hub_download(
            repo_id=repo_id,
            filename=VARIANT_FILENAMES[variant],
            revision=revision,
            token=token,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
        )
        return cls(ckpt_path, device=device)

    @staticmethod
    def featurize_smiles(smiles_list: list[str], workers: int = 8) -> list[dict[str, Any] | None]:
        if not smiles_list:
            return []
        if workers <= 1 or len(smiles_list) < 32:
            return _feat_chunk_worker(smiles_list)
        chunks = [smiles_list[i : i + 128] for i in range(0, len(smiles_list), 128)]
        out = []
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            for part in ex.map(_feat_chunk_worker, chunks):
                out.extend(part)
        return out

    @torch.inference_mode()
    def predict(
        self,
        smiles: str,
        ce: float = 30.0,
        adduct: str = "[M+H]+",
        instrument: str = "Orbitrap",
        top_k: int = 128,
        min_rel_intensity: float = 1e-3,
    ) -> dict[str, Any]:
        """Predict an MS/MS spectrum for a single SMILES string."""
        if adduct not in self.adduct_vocab:
            raise ValueError(f"Unsupported adduct {adduct!r}; checkpoint supports {list(self.adduct_vocab)}")
        pred = self.predict_spectra([smiles], [float(ce)], [instrument], top_k=top_k, return_exact=True, workers=1)[0]
        if pred is None or len(pred[2]) == 0:
            return {
                "smiles": smiles,
                "adduct": adduct,
                "collision_energy": float(ce),
                "instrument": instrument,
                "mz": [],
                "intensity": [],
                "sqrt_intensity": [],
            }
        mzs = pred[2].astype(np.float64)
        svs = pred[3].astype(np.float64)
        rel = svs * svs
        mx = float(rel.max())
        if mx > 0.0:
            rel = rel / mx
        keep = rel >= float(min_rel_intensity)
        mzs, rel = mzs[keep], rel[keep]
        return {
            "smiles": smiles,
            "adduct": adduct,
            "collision_energy": float(ce),
            "instrument": instrument,
            "mz": [round(float(x), 5) for x in mzs],
            "intensity": [round(float(x), 5) for x in rel],
            "sqrt_intensity": [round(float(math.sqrt(x)), 5) for x in rel],
        }

    @torch.inference_mode()
    def predict_spectra(
        self,
        smiles_list: list[str],
        collision_energies: list[float],
        instruments: list[str] | None = None,
        batch_size: int = 128,
        large_batch_size: int = 56,
        top_k: int = 128,
        return_exact: bool = True,
        workers: int = 8,
    ) -> list[tuple | None]:
        """Predict binned (and optional exact m/z) MS/MS spectra for a batch of (SMILES, CE, instrument) queries."""
        if instruments is None:
            instruments = ["unknown"] * len(smiles_list)
        feats = self.featurize_smiles(smiles_list, workers=workers)
        res: list[tuple | None] = [None] * len(feats)
        valid = [i for i, f in enumerate(feats) if f is not None]
        if not valid:
            return res
        valid.sort(key=lambda i: (len(feats[i]["atom_feat"]) > DAG_HA_THRESH, len(feats[i]["atom_feat"])))

        batches: list[list[int]] = []
        s = 0
        while s < len(valid):
            is_l = len(feats[valid[s]]["atom_feat"]) > DAG_HA_THRESH
            bs = large_batch_size if is_l else batch_size
            e = s
            while e < len(valid) and (e - s) < bs and (len(feats[valid[e]]["atom_feat"]) > DAG_HA_THRESH) == is_l:
                e += 1
            batches.append(valid[s:e])
            s = e

        use_bf16 = self.device.type == "cuda"
        for idx in batches:
            b_cpu = collate_pathdag(
                [feats[i] for i in idx],
                [collision_energies[i] for i in idx],
                [self.INS_MAP.get(str(instruments[i]), 2) for i in idx],
                max_pool=self.max_pool,
                bond_feat_dim=self.bond_feat_dim,
            )
            b = {k: (v.to(self.device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b_cpu.items()}
            ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()
            with ctx:
                o = self.model(b)
            out = o["out"]
            k_eff = min(top_k, out.shape[1])
            tv, ti = torch.topk(out[..., 1].float(), k=k_eff, dim=1)
            tmz = torch.gather(out[..., 0].float(), 1, ti).cpu().numpy()
            tv_np = tv.cpu().numpy()
            for bi, orig_i in enumerate(idx):
                m_row, v_row = tmz[bi], tv_np[bi]
                ok = (v_row > 1e-4) & (m_row > 0.0) & (m_row < UPPER_MZ)
                m_row, v_row = m_row[ok], v_row[ok]
                if len(m_row) == 0:
                    res[orig_i] = (
                        (np.zeros(0, np.int64), np.zeros(0, np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32))
                        if return_exact
                        else (np.zeros(0, np.int64), np.zeros(0, np.float32))
                    )
                    continue
                bins = np.floor(m_row.astype(np.float64) * BIN_SCALE).astype(np.int64) + 1
                okb = (bins >= 0) & (bins < NBINS)
                bins, m_ok, v_ok = bins[okb], m_row[okb], v_row[okb]
                ub, inv = np.unique(bins, return_inverse=True)
                bv = np.zeros(len(ub), dtype=np.float32)
                np.maximum.at(bv, inv, v_ok)
                if return_exact:
                    mo = np.argsort(m_ok)
                    res[orig_i] = (ub, bv, m_ok[mo].astype(np.float32), v_ok[mo].astype(np.float32))
                else:
                    res[orig_i] = (ub, bv)
        return res
