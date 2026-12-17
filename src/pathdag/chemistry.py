"""Molecular featurization, 8-dim bond-physics edge features, adaptive fragmentation DAG, and 48 rearrangement channels."""
from __future__ import annotations

from typing import Any

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

UPPER_MZ = 1500.0
NBINS = 150000
BIN_SCALE = (NBINS - 1) / UPPER_MZ  # 149999 / 1500 (exact 0.01 Da grid)

H_MASS = 1.007825032
E_MASS = 0.000548580
PROTON_MASS = H_MASS - E_MASS  # 1.007276452
ION_MASS_MAP: dict[str, float] = {
    "[M+H]+": 1.00727647,
    "[M+Na]+": 22.989218,
    "[M-H]-": -1.00727647,
}

ELEM_MASS: tuple[float, ...] = (
    12.0,
    14.003074005,
    15.994914620,
    31.972071174,
    30.973761998,
    18.998403163,
    34.968852682,
    78.9183376,
    126.904473,
    11.0093054,
    27.9769265,
    79.9165218,
    0.0,
)
EL: dict[str, int] = {s: i for i, s in enumerate("C N O S P F Cl Br I B Si Se".split())}
PAULING_EN: dict[str, float] = {
    "C": 2.55, "N": 3.04, "O": 3.44, "S": 2.58, "P": 2.19,
    "F": 3.98, "Cl": 3.16, "Br": 2.96, "I": 2.66, "B": 2.04, "Si": 1.90, "Se": 2.55,
}
HALOGENS = {"F", "Cl", "Br", "I"}

HT = Chem.HybridizationType
HYB = {HT.SP: 1, HT.SP2: 2, HT.SP3: 3, HT.SP3D: 4, HT.SP3D2: 5}
BT = Chem.BondType
BOND = {BT.SINGLE: 1, BT.DOUBLE: 2, BT.TRIPLE: 3, BT.AROMATIC: 4}
_KEK_TYPEW = {BT.SINGLE: 1, BT.DOUBLE: 2, BT.TRIPLE: 3, BT.AROMATIC: 1}
_PTBL = Chem.GetPeriodicTable()

MAXAT = 100
DAG_CAP_SMALL = 512
DAG_CAP_LARGE = 1024
DAG_HA_THRESH = 35

ATOM_VOCAB: tuple[int, ...] = (14, 2, 8, 8, 6, 2, 16, 8)
BOND_VOCAB_V1: tuple[int, ...] = (6, 2, 2)
BOND_VOCAB_V2: tuple[int, ...] = (6, 2, 2, 16, 2, 8, 8, 6)
NSHIFT = 13
SHIFTS: tuple[int, ...] = tuple(range(-6, 7))

# 48 Rearrangement / Non-Subgraph Neutral-Loss & Low-Mass Diagnostic Channels
# Format: (name, is_neutral_loss, C, H, N, O, S, P)
C_MASS, N_MASS, O_MASS, S_MASS, P_MASS = (
    12.0,
    14.003074005,
    15.994914620,
    31.972071174,
    30.973761998,
)
_C_M, _H_M, _N_M, _O_M, _S_M, _P_M = C_MASS, H_MASS, N_MASS, O_MASS, S_MASS, P_MASS

REARR_CHANNELS: list[tuple[str, bool, int, int, int, int, int, int]] = [
    # 17 Primary Non-Subgraph Neutral Losses
    ("-H2O", True, 0, 2, 0, 1, 0, 0),
    ("-2H2O", True, 0, 4, 0, 2, 0, 0),
    ("-CO", True, 1, 0, 0, 1, 0, 0),
    ("-CO2", True, 1, 0, 0, 2, 0, 0),
    ("-NH3", True, 0, 3, 1, 0, 0, 0),
    ("-CH2O", True, 1, 2, 0, 1, 0, 0),
    ("-C2H2O", True, 2, 2, 0, 1, 0, 0),
    ("-C2H4", True, 2, 4, 0, 0, 0, 0),
    ("-CH3OH", True, 1, 4, 0, 1, 0, 0),
    ("-HCOOH", True, 1, 2, 0, 2, 0, 0),
    ("-C3H6", True, 3, 6, 0, 0, 0, 0),
    ("-SO3", True, 0, 0, 0, 3, 1, 0),
    ("-HPO3", True, 0, 1, 0, 3, 0, 1),
    ("-C5H8O4", True, 5, 8, 0, 4, 0, 0),
    ("-C6H10O5", True, 6, 10, 0, 5, 0, 0),
    ("-C6H8O6", True, 6, 8, 0, 6, 0, 0),
    ("-C7H6O5", True, 7, 6, 0, 5, 0, 0),
    # 15 Concerted / Dual Neutral Losses
    ("-3H2O", True, 0, 6, 0, 3, 0, 0),
    ("-H2O-NH3", True, 0, 5, 1, 1, 0, 0),
    ("-H2O-CO2", True, 1, 2, 0, 3, 0, 0),
    ("-2CO", True, 2, 0, 0, 2, 0, 0),
    ("-CO-CO2", True, 2, 0, 0, 3, 0, 0),
    ("-H2O-CH3OH", True, 1, 6, 0, 2, 0, 0),
    ("-H2O-C2H2O", True, 2, 4, 0, 2, 0, 0),
    ("-H2O-C2H4", True, 2, 6, 0, 1, 0, 0),
    ("-NH3-CO", True, 1, 3, 1, 1, 0, 0),
    ("-NH3-CO2", True, 1, 3, 1, 2, 0, 0),
    ("-CH2O-H2O", True, 1, 4, 0, 2, 0, 0),
    ("-C2H2O-CO", True, 3, 2, 0, 2, 0, 0),
    ("-C6H10O5-H2O", True, 6, 12, 0, 6, 0, 0),
    ("-C6H10O4", True, 6, 10, 0, 4, 0, 0),
    ("-H3PO4", True, 0, 3, 0, 4, 0, 1),
    # 16 Low-Mass Rearrangement / Diagnostic Ions (positive-mode cations)
    ("C4H9+", False, 4, 9, 0, 0, 0, 0),
    ("C5H9+", False, 5, 9, 0, 0, 0, 0),
    ("C5H11+", False, 5, 11, 0, 0, 0, 0),
    ("C6H5+", False, 6, 5, 0, 0, 0, 0),
    ("C6H7+", False, 6, 7, 0, 0, 0, 0),
    ("C7H7+", False, 7, 7, 0, 0, 0, 0),
    ("C7H5O+", False, 7, 5, 0, 1, 0, 0),
    ("C8H9+", False, 8, 9, 0, 0, 0, 0),
    ("C7H7O+", False, 7, 7, 0, 1, 0, 0),
    ("C7H5O2+", False, 7, 5, 0, 2, 0, 0),
    ("C5H6N5+", False, 5, 6, 5, 0, 0, 0),
    ("C5H15NO4P+", False, 5, 15, 1, 4, 0, 1),
    ("C6H9O4+", False, 6, 9, 0, 4, 0, 0),
    ("C6H11O5+", False, 6, 11, 0, 5, 0, 0),
    ("C4H6N+", False, 4, 6, 1, 0, 0, 0),
    ("C4H8N+", False, 4, 8, 1, 0, 0, 0),
]
N_REARR = len(REARR_CHANNELS)


def _has_double_o_or_s(atom) -> bool:
    for nb in atom.GetBonds():
        if nb.GetBondType() == BT.DOUBLE and nb.GetOtherAtom(atom).GetSymbol() in ("O", "S"):
            return True
    return False


def _has_double_o(atom) -> bool:
    for nb in atom.GetBonds():
        if nb.GetBondType() == BT.DOUBLE and nb.GetOtherAtom(atom).GetSymbol() == "O":
            return True
    return False


def _is_pi_adjacent(atom, exclude_idx: int) -> bool:
    if atom.GetIsAromatic():
        return True
    for nb in atom.GetBonds():
        other = nb.GetOtherAtom(atom)
        if other.GetIdx() == exclude_idx:
            continue
        if nb.GetBondType() in (BT.DOUBLE, BT.TRIPLE, BT.AROMATIC):
            return True
    return False


def _count_hetero_neighbors(atom) -> int:
    return sum(1 for na in atom.GetNeighbors() if na.GetSymbol() in ("O", "N", "S"))


def compute_bond_physics_8d(mol) -> np.ndarray:
    """Compute 8-dim bond-physics categorical edge features (E, 8) uint8 for a canonical RDKit mol."""
    bl = list(mol.GetBonds())
    if not bl:
        return np.zeros((0, 8), dtype=np.uint8)
    ri = mol.GetRingInfo()
    out = np.zeros((len(bl), 8), dtype=np.uint8)

    for idx, b in enumerate(bl):
        u, v = b.GetBeginAtom(), b.GetEndAtom()
        su, sv = u.GetSymbol(), v.GetSymbol()
        bt = b.GetBondType()
        btype = BOND.get(bt, 1)
        is_conj = 1 if b.GetIsConjugated() else 0
        in_ring = 1 if b.IsInRing() else 0
        min_ring = min(ri.MinBondRingSize(b.GetIdx()), 15) if in_ring else 0

        is_amide = bt == BT.SINGLE and (
            (su == "C" and sv == "N" and _has_double_o_or_s(u))
            or (sv == "C" and su == "N" and _has_double_o_or_s(v))
        )
        is_rot = 1 if (
            bt == BT.SINGLE and not in_ring and not is_conj and not is_amide
            and u.GetDegree() > 1 and v.GetDegree() > 1
        ) else 0

        pair = {su, sv}
        if su == "C" and sv == "C":
            pol = 0
        elif pair == {"C", "N"}:
            pol = 1
        elif pair == {"C", "O"}:
            pol = 2
        elif (su == "C" and sv in ("S", "P")) or (sv == "C" and su in ("S", "P")):
            pol = 3
        elif (su == "C" and sv in HALOGENS) or (sv == "C" and su in HALOGENS):
            pol = 4
        elif su in ("N", "O") and sv in ("N", "O"):
            pol = 5
        elif (su in ("S", "P") and sv in ("O", "N")) or (sv in ("S", "P") and su in ("O", "N")):
            pol = 6
        else:
            pol = 7

        motif = 0
        if bt == BT.SINGLE and (
            (su in ("S", "P") and sv in ("O", "N") and _has_double_o(u))
            or (sv in ("S", "P") and su in ("O", "N") and _has_double_o(v))
        ):
            motif = 6
        elif is_amide:
            motif = 1
        elif bt == BT.SINGLE and (
            (su == "C" and sv == "O" and _has_double_o(u))
            or (sv == "C" and su == "O" and _has_double_o(v))
        ):
            motif = 2
        elif bt == BT.SINGLE and (
            (su == "C" and sv in ("O", "N") and _count_hetero_neighbors(u) >= 2)
            or (sv == "C" and su in ("O", "N") and _count_hetero_neighbors(v) >= 2)
        ):
            motif = 3
        elif bt == BT.SINGLE and not in_ring and (
            (su == "C" and _is_pi_adjacent(u, v.GetIdx()))
            or (sv == "C" and _is_pi_adjacent(v, u.GetIdx()))
            or (su == "C" and sv == "C" and (
                any(_is_pi_adjacent(na, u.GetIdx()) for na in u.GetNeighbors() if na.GetIdx() != v.GetIdx())
                or any(_is_pi_adjacent(na, v.GetIdx()) for na in v.GetNeighbors() if na.GetIdx() != u.GetIdx())
            ))
        ):
            motif = 5
        elif bt == BT.SINGLE and ((su == "C" and sv in ("O", "S")) or (sv == "C" and su in ("O", "S"))):
            motif = 4
        elif bt in (BT.DOUBLE, BT.TRIPLE) and (su != "C" or sv != "C"):
            motif = 7
        elif in_ring and u.IsInRing() and v.IsInRing() and ri.NumBondRings(b.GetIdx()) >= 2:
            motif = 7

        en_diff = abs(PAULING_EN.get(su, 2.50) - PAULING_EN.get(sv, 2.50))
        en_bin = 0 if en_diff < 0.15 else (1 if en_diff < 0.45 else (2 if en_diff < 0.75 else (3 if en_diff < 1.10 else 4)))
        out[idx] = (btype, is_conj, in_ring, min_ring, is_rot, pol, motif, en_bin)
    return out


def _monoisotopic_atom_weight(atom) -> float:
    iso = atom.GetIsotope()
    if iso != 0:
        return float(_PTBL.GetMassForIsotope(atom.GetSymbol(), iso))
    return float(_PTBL.GetMostCommonIsotopeMass(atom.GetSymbol()))


def enumerate_connected_subgraphs_dag(
    mol,
    max_depth: int = 3,
    max_broken_bonds: int = 6,
    pool_cap: int | None = None,
) -> dict[str, Any]:
    """Pure-Python/NumPy connected-subgraph fragmentation DAG enumerator (depth <= 3, adaptive 512/1024 cap).

    Uses Kekulized bond-order cleavage weights (C-C = 2 * bond_order, heteroatom bond = 1 * bond_order),
    Tarjan articulation-point splitting with 1-step WL environment symmetry deduplication, and contracted
    DAG edges matching training-time PathDAG caches.
    """
    mol_kek = Chem.Mol(mol)
    Chem.Kekulize(mol_kek, clearAromaticFlags=True)
    n = mol_kek.GetNumAtoms()
    if pool_cap is None:
        pool_cap = DAG_CAP_LARGE if n > DAG_HA_THRESH else DAG_CAP_SMALL

    atom_symbols = [a.GetSymbol() for a in mol_kek.GetAtoms()]
    atom_hs = np.array([a.GetNumImplicitHs() + a.GetNumExplicitHs() for a in mol_kek.GetAtoms()], dtype=np.int64)
    total_hs = int(atom_hs.sum())
    atom_weights = np.array([_monoisotopic_atom_weight(a) for a in mol_kek.GetAtoms()], dtype=np.float64)
    atom_weights_h = atom_weights + atom_hs * H_MASS

    bonded_atoms: list[list[int]] = [[] for _ in range(n)]
    bonded_types: list[list[int]] = [[] for _ in range(n)]
    bond_inds: list[tuple[int, int]] = []
    bond_scores: list[int] = []
    seen_bonds: set[int] = set()
    for b in mol_kek.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bt = _KEK_TYPEW.get(b.GetBondType(), 1)
        bonded_atoms[u].append(v)
        bonded_atoms[v].append(u)
        bonded_types[u].append(bt)
        bonded_types[v].append(bt)
        bb = (1 << u) | (1 << v)
        if bb not in seen_bonds:
            seen_bonds.add(bb)
            bond_inds.append((u, v))
            hetero_w = 1 if (atom_symbols[u] != "C" or atom_symbols[v] != "C") else 2
            bond_scores.append(bt * hetero_w)

    # 1-step environment multiset hash (exact integer multiset digit per atom)
    k_bits = max(n, 1).bit_length()
    envid: dict[tuple[str, tuple[str, ...]], int] = {}
    labs = [[f"{t}_{atom_symbols[a]}" for a, t in zip(bonded_atoms[i], bonded_types[i])] for i in range(n)]
    E_cache: list[list[int | None]] = [[None] * (1 << len(bonded_atoms[i])) for i in range(n)]
    nb = [
        [
            (a, 1 << a, 1 << j, 1 << bonded_atoms[a].index(i), t)
            for j, (a, t) in enumerate(zip(bonded_atoms[i], bonded_types[i]))
        ]
        for i in range(n)
    ]

    def _env(i: int, loc_mask: int) -> int:
        e = E_cache[i][loc_mask]
        if e is None:
            lab = (atom_symbols[i], tuple(sorted(s for j, s in enumerate(labs[i]) if (loc_mask >> j) & 1)))
            eid = envid.setdefault(lab, len(envid))
            e = E_cache[i][loc_mask] = 1 << (k_bits * eid)
        return e

    def _scan(F: int, atoms: list[int]):
        loc = [0] * n
        ev = [0] * n
        nbf: list[list[int] | None] = [None] * n
        K = 0
        for i in atoms:
            lm, lst = 0, []
            for a, ab, lb, _, _ in nb[i]:
                if ab & F:
                    lm |= lb
                    lst.append(a)
            loc[i], nbf[i] = lm, lst
            e = E_cache[i][lm]
            if e is None:
                e = _env(i, lm)
            ev[i] = e
            K += e

        disc = [-1] * n
        low = [0] * n
        sub = [0] * n
        ssum = [0] * n
        sep: list[list[tuple[int, int]] | None] = [None] * n
        troot = [0] * n
        t_cur = 0
        for r in atoms:
            if disc[r] >= 0:
                continue
            disc[r] = low[r] = t_cur
            t_cur += 1
            sub[r], ssum[r], sep[r], troot[r] = 1 << r, ev[r], [], r
            stack = [(r, -1, iter(nbf[r] or ()))]
            while stack:
                v, p, it_v = stack[-1]
                for w in it_v:
                    if disc[w] >= 0:
                        if w != p and disc[w] < low[v]:
                            low[v] = disc[w]
                    else:
                        disc[w] = low[w] = t_cur
                        t_cur += 1
                        sub[w], ssum[w], sep[w], troot[w] = 1 << w, ev[w], [], r
                        stack.append((w, v, iter(nbf[w] or ())))
                        break
                else:
                    stack.pop()
                    if p >= 0:
                        if low[v] < low[p]:
                            low[p] = low[v]
                        sub[p] |= sub[v]
                        ssum[p] += ssum[v]
                        if low[v] >= disc[p]:
                            sep[p].append((sub[v], ssum[v]))
        return loc, ev, K, sub, ssum, sep, troot

    root = (1 << n) - 1
    root_key = sum(_env(i, sum(t[2] for t in nb[i] if t[1] & root)) for i in range(n))
    ents: list[dict[str, Any]] = [dict(frag=root, parents=[], max_broken=0, depth=0)]
    key2id: dict[int, int] = {root_key: 0}
    cur = [0]

    for step in range(max_depth):
        nxt_front: list[int] = []
        depth = step + 1
        for pid in cur:
            pe = ents[pid]
            F, pb = pe["frag"], pe["max_broken"]
            atoms = [i for i in range(n) if (F >> i) & 1]
            loc, ev, K, sub, ssum, sep, troot = _scan(F, atoms)
            for x in atoms:
                nl = [t for t in nb[x] if t[1] & F]
                if not nl:
                    continue
                xb = 1 << x
                comps = sep[x] or []
                if len(nl) == 1 or not comps:
                    d_delta = 0
                    for a, _, _, xl, _ in nl:
                        l2 = loc[a] ^ xl
                        d_delta += (E_cache[a][l2] or _env(a, l2)) - ev[a]
                    if len(nl) == 1:
                        C, key, mb = F ^ xb, K - ev[x] + d_delta, pb + nl[0][4]
                    else:
                        first = next(iter({t[0] for t in nl}))
                        r = troot[x]
                        C, key = sub[r] ^ xb, ssum[r] - ev[x] + d_delta
                        mb = pb + next(t[4] for t in nl if t[0] == first)
                    eid = key2id.get(key)
                    if eid is None:
                        key2id[key] = len(ents)
                        nxt_front.append(len(ents))
                        ents.append(dict(frag=C, parents=[pid], max_broken=mb, depth=depth))
                    elif ents[eid]["max_broken"] == mb:
                        ents[eid]["parents"].append(pid)
                    continue

                dy: dict[int, int] = {}
                bt_map: dict[int, int] = {}
                for a, _, _, xl, t in nl:
                    l2 = loc[a] ^ xl
                    dy[a] = (E_cache[a][l2] or _env(a, l2)) - ev[a]
                    bt_map[a] = t
                r = troot[x]
                rest, rsum = sub[r] ^ xb, ssum[r] - ev[x]
                for m_c, sm_c in comps:
                    rest ^= m_c
                    rsum -= sm_c
                done = 0
                for a in {t[0] for t in nl}:
                    ab = 1 << a
                    if ab & done:
                        continue
                    for m_c, sm_c in comps:
                        if ab & m_c:
                            C, S = m_c, sm_c
                            break
                    else:
                        C, S = rest, rsum
                    if C == ab:
                        continue
                    done |= C
                    for y, dd in dy.items():
                        if (1 << y) & C:
                            S += dd
                    mb = pb + bt_map[a]
                    eid = key2id.get(S)
                    if eid is None:
                        key2id[S] = len(ents)
                        nxt_front.append(len(ents))
                        ents.append(dict(frag=C, parents=[pid], max_broken=mb, depth=depth))
                    elif ents[eid]["max_broken"] == mb:
                        ents[eid]["parents"].append(pid)
        cur = nxt_front

    F_tot = len(ents)
    fr_ints = [e["frag"] for e in ents]
    mask_all = np.frombuffer(b"".join(f.to_bytes(16, "little") for f in fr_ints), np.uint8).reshape(F_tot, 16)
    A = np.unpackbits(mask_all, axis=1, bitorder="little")[:, :n]
    nat_all = A.sum(axis=1)
    if bond_inds:
        bi_arr = np.asarray(bond_inds, dtype=np.int64)
        bs_arr = np.asarray(bond_scores, dtype=np.int64)
        score_all = (A[:, bi_arr[:, 0]] != A[:, bi_arr[:, 1]]).astype(np.int64) @ bs_arr
    else:
        score_all = np.zeros(F_tot, dtype=np.int64)

    mass_all = np.zeros(F_tot, dtype=np.float64)
    for a_i in range(n):
        mass_all += np.where(A[:, a_i].astype(bool), atom_weights_h[a_i], 0.0)
    hs_all = A.astype(np.int64) @ atom_hs
    mb_all = np.array([e["max_broken"] for e in ents], dtype=np.int64)
    depth_all = np.array([e["depth"] for e in ents], dtype=np.int64)
    mr_all = np.minimum(np.minimum(hs_all, max_broken_bonds), mb_all)
    ma_all = np.minimum(np.minimum(total_hs - hs_all, max_broken_bonds), mb_all)

    order = np.lexsort((-nat_all, score_all))
    k = min(pool_cap, F_tot)
    o_k = order[:k]
    pmask = mask_all[o_k]

    pool = {
        "mask": pmask,
        "nat": nat_all[o_k].astype(np.uint8),
        "mass0": mass_all[o_k].astype(np.float64),
        "shift_lo": (-mr_all[o_k]).astype(np.int8),
        "shift_hi": ma_all[o_k].astype(np.int8),
        "score": score_all[o_k].astype(np.float32),
        "depth": depth_all[o_k].astype(np.uint8),
        "broken": mb_all[o_k].astype(np.uint8),
    }

    # Contracted DAG edges across dropped intermediates
    pos = np.full(F_tot, -1, dtype=np.int64)
    pos[o_k] = np.arange(k, dtype=np.int64)
    par = [e["parents"] for e in ents]
    S_l: list[int] = []
    D_l: list[int] = []
    H_l: list[int] = []
    for c in o_k[1:]:
        seen: set[int] = set()
        front = set(par[c])
        hop = 1
        while front:
            nxt: set[int] = set()
            for q in front:
                if q in seen:
                    continue
                seen.add(q)
                if pos[q] >= 0:
                    S_l.append(int(pos[q]))
                    D_l.append(int(pos[c]))
                    H_l.append(hop)
                else:
                    nxt.update(par[q])
            front = nxt - seen
            hop += 1

    # Single-step subset pairs among retained pool nodes
    w = np.ascontiguousarray(pmask).view(np.uint64)
    bits = np.unpackbits(pmask, axis=1, bitorder="little")[:, :n]
    adj = np.zeros((n, n), dtype=np.int16)
    if bond_inds:
        bi_arr = np.asarray(bond_inds, dtype=np.int64)
        adj[bi_arr[:, 0], bi_arr[:, 1]] = 1
        adj[bi_arr[:, 1], bi_arr[:, 0]] = 1
    bd = ((bits.astype(np.int16) @ adj) > 0) & (bits == 0)
    bw = np.packbits(np.pad(bd, ((0, 0), (0, 128 - n))), axis=1, bitorder="little").view(np.uint64)
    sub_m = ((w[None, :, :] & ~w[:, None, :]) == 0).all(-1)
    x_m = bw[None, :, :] & w[:, None, :]
    nz = (x_m != 0).sum(-1)
    one = (nz == 1) & ((x_m & (x_m - np.uint64(1))) == 0).all(-1)
    ok = sub_m & one
    ok[:, 0] = False
    P_s, C_s = np.nonzero(ok)

    S_all = np.r_[np.asarray(S_l, dtype=np.int64), P_s]
    D_all = np.r_[np.asarray(D_l, dtype=np.int64), C_s]
    H_all = np.r_[np.asarray(H_l, dtype=np.int64), np.ones(len(P_s), dtype=np.int64)]
    if len(S_all):
        key_e = S_all * 4096 + D_all
        o2 = np.lexsort((H_all, key_e))
        keep = np.r_[True, key_e[o2][1:] != key_e[o2][:-1]]
        S_all, D_all, H_all = S_all[o2][keep], D_all[o2][keep], H_all[o2][keep]

    return {
        "total": int(F_tot),
        "amass": atom_weights_h,
        "pool": pool,
        "edge_src": S_all.astype(np.int16),
        "edge_dst": D_all.astype(np.int16),
        "edge_hops": H_all.astype(np.uint8),
    }


def featurize_molecule(smiles: str, max_depth: int = 3, pool_cap: int | None = None) -> dict[str, Any] | None:
    """Featurize a SMILES string into PathDAG graph + 8-dim bond physics + adaptive fragmentation DAG."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not (1 < mol.GetNumAtoms() <= MAXAT):
        return None
    try:
        can = Chem.MolToSmiles(Chem.RemoveHs(mol), canonical=True)
        mol = Chem.MolFromSmiles(can)
        if mol is None or not (1 < mol.GetNumAtoms() <= MAXAT):
            return None
        n = mol.GetNumAtoms()
        ri = mol.GetRingInfo()
        af = np.array(
            [
                [
                    EL.get(a.GetSymbol(), 12),
                    a.GetIsAromatic(),
                    min(a.GetDegree(), 15),
                    a.GetTotalNumHs(),
                    min(max(a.GetFormalCharge() + 2, 0), 5),
                    a.IsInRing(),
                    min(ri.MinAtomRingSize(a.GetIdx()), 15) if a.IsInRing() else 0,
                    HYB.get(a.GetHybridization(), 0),
                ]
                for a in mol.GetAtoms()
            ],
            dtype=np.uint8,
        )
        bl = list(mol.GetBonds())
        bonds = np.array([[b.GetBeginAtomIdx(), b.GetEndAtomIdx()] for b in bl], dtype=np.int16).reshape(-1, 2)
        bf = compute_bond_physics_8d(mol)
        spd = np.minimum(Chem.GetDistanceMatrix(mol), 15).astype(np.uint8)
        dag = enumerate_connected_subgraphs_dag(mol, max_depth=max_depth, pool_cap=pool_cap)
        return {
            "atom_feat": af,
            "amass": dag["amass"],
            "bonds": bonds,
            "bond_feat": bf,
            "spd": spd.ravel(),
            "total": dag["total"],
            "pool": dag["pool"],
            "edge_src": dag["edge_src"],
            "edge_dst": dag["edge_dst"],
            "edge_hops": dag["edge_hops"],
        }
    except Exception:
        return None
