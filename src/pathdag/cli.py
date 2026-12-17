"""Command-line interface for PathDAG spectrum prediction."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pathdag.predictor import DEFAULT_HF_REPO_ID, VARIANT_FILENAMES, PathDAGPredictor


def main() -> None:
    ap = argparse.ArgumentParser(description="Predict a tandem mass spectrum from SMILES using PathDAG.")
    ap.add_argument("--smiles", type=str, required=True, help="Input molecule SMILES string")
    ap.add_argument("--ce", type=float, default=30.0, help="Collision energy in eV (default: 30.0)")
    ap.add_argument("--adduct", type=str, default="[M+H]+", help="Precursor adduct (default: [M+H]+)")
    ap.add_argument(
        "--instrument",
        type=str,
        default="Orbitrap",
        choices=["Orbitrap", "QTOF", "unknown"],
        help="Mass analyzer type (default: Orbitrap)",
    )
    ap.add_argument(
        "--variant",
        type=str,
        default="v2-isocl",
        choices=sorted(VARIANT_FILENAMES),
        help="Pretrained checkpoint variant on HuggingFace Hub (default: v2-isocl)",
    )
    ap.add_argument("--repo-id", type=str, default=DEFAULT_HF_REPO_ID, help="HuggingFace repo ID")
    ap.add_argument("--ckpt", type=Path, default=None, help="Optional local checkpoint path (skips HuggingFace download)")
    ap.add_argument("--device", type=str, default="auto", help="Device: auto, cuda, or cpu (default: auto)")
    ap.add_argument("--top-k", type=int, default=128, help="Maximum candidate peaks to retain (default: 128)")
    ap.add_argument("--min-rel-intensity", type=float, default=1e-3, help="Relative intensity cutoff (default: 0.001)")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional path to write JSON output")
    args = ap.parse_args()

    if args.ckpt is not None:
        predictor = PathDAGPredictor(args.ckpt, device=args.device)
    else:
        predictor = PathDAGPredictor.from_pretrained(repo_id=args.repo_id, variant=args.variant, device=args.device)

    spectrum = predictor.predict(
        smiles=args.smiles,
        ce=args.ce,
        adduct=args.adduct,
        instrument=args.instrument,
        top_k=args.top_k,
        min_rel_intensity=args.min_rel_intensity,
    )
    payload = json.dumps(spectrum, indent=2)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(payload + "\n")
    else:
        print(payload)


if __name__ == "__main__":
    main()
