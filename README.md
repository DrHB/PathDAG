# PathDAG

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C.svg)](https://pytorch.org/)
[![Paper](https://img.shields.io/badge/Paper-PDF-B31B1B.svg)](paper/PathDAG.pdf)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Asimo%2FPathDAG-FFD21E.svg)](https://huggingface.co/Asimo/PathDAG)

**Paper:** [`PathDAG.pdf`](paper/PathDAG.pdf) · **Model Weights:** [`Asimo/PathDAG`](https://huggingface.co/Asimo/PathDAG) · **Companion Retrieval Pipeline:** [`DrHB/ARBITER-MS`](https://github.com/DrHB/ARBITER-MS) ([paper](https://github.com/DrHB/ARBITER-MS/blob/main/paper/ARBITER-MS.pdf), [weights](https://huggingface.co/Asimo/ARBITER-MS)) · **CASMI 2026 Solution:** [8th Place (Solo Gold)](https://github.com/DrHB/casmi26-8th-place-solution)

PathDAG simulates tandem mass spectra (MS/MS) from 2D molecular structures over contracted molecular cleavage directed acyclic graphs, propagating parent-to-child pathway weights with `PathFlow` and adding a 48-channel precursor-dependent neutral-loss and diagnostic-ion head. For candidate ranking, checkpoints can be fine-tuned with listwise Isomer-Contrastive Learning (`IsoCL`) and scored across five collision energies (`12, 24, 38, 55, 75 eV`) using Collision-Energy Mixture (`CEMix`) reranking.

Full architecture details, training provenance, intended scope, and limitations are documented in [`MODEL_CARD.md`](MODEL_CARD.md).

## Installation

```bash
git clone https://github.com/DrHB/PathDAG.git
cd PathDAG
pip install -e .
```

## Quickstart

Python API (downloads public pretrained weights automatically from Hugging Face):

```python
from pathdag import PathDAGPredictor

model = PathDAGPredictor.from_pretrained("Asimo/PathDAG", variant="v2-isocl")
spec = model.predict("CC(=O)Oc1ccccc1C(=O)O", ce=30.0, adduct="[M+H]+", instrument="Orbitrap")
print(list(zip(spec["mz"], spec["intensity"]))[:5])
```

Command line:

```bash
pathdag-predict --smiles "CC(=O)Oc1ccccc1C(=O)O" --ce 30 --adduct "[M+H]+" --instrument Orbitrap --variant v2-isocl
```

## MassSpecGym v1.5 Comparison (`MCES >= 10`, `n = 9,954`, `|C| <= 256`)

All rows below are evaluated under the standardized MassSpecGym v1.5 canonical 2D candidate-pool protocol on `[M+H]+` queries (`0.01 Da` sqrt-intensity cosine and sqrt-intensity spectral entropy on reference structures; batched GPU forward latency on one NVIDIA RTX A6000 at `batch_size=128`, excluding CPU graph construction and multi-energy reranking):

| Simulator | Ranking rule | GPU (`ms/spec`) | Cosine (`0.01 Da`) | Spectral entropy | Mass Hit@1 [99.9% CI] | Formula Hit@1 [99.9% CI] |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `GLACIER recovery` | Spectral entropy | 0.432 | 0.5795 | 0.5061 | 68.30% [66.77, 69.82] | 48.14% [46.48, 49.82] |
| `GLACIER CF` | Spectral entropy | 0.430 | 0.5770 | 0.4492 | 66.68% [65.11, 68.14] | 48.94% [47.30, 50.51] |
| `GLACIER CF` | `CEMix` (5-CE) | 0.430 | 0.5770 | 0.4492 | 67.65% [66.09, 69.18] | 49.65% [47.99, 51.22] |
| **`PathDAG v2`** (`pathdag_v2.pt`) | Spectral entropy | 0.656 | **0.5950** | **0.5237** | 70.44% [68.98, 71.93] | 51.57% [49.85, 53.27] |
| **`PathDAG v2`** (`pathdag_v2.pt`) | `CEMix` (5-CE) | 0.656 | **0.5950** | **0.5237** | **70.79%** [69.28, 72.30] | 51.45% [49.80, 53.11] |
| **`PathDAG v2 + IsoCL`** (`pathdag_v2_isocl.pt`) | Spectral entropy | 0.656 | 0.5862 | 0.5174 | 69.80% [68.27, 71.30] | 51.55% [49.83, 53.14] |
| **`PathDAG v2 + IsoCL`** (`pathdag_v2_isocl.pt`) | `CEMix` (5-CE) | 0.656 | 0.5862 | 0.5174 | 70.46% [68.99, 71.97] | **51.88%** [50.20, 53.55] |

On larger molecules (`>35` heavy atoms, `n = 2,584`), `PathDAG v2 + IsoCL` with `CEMix` reaches `52.01%` Mass Hit@1 and `34.17%` Formula Hit@1 compared with `46.56% / 30.22%` (`47.14% / 30.34%` with `CEMix`) for `GLACIER CF`; for historical context under the earlier MassSpecGym v1.0 protocol, published Mass / Formula Hit@1 scores were `46.64% / 31.93%` for FraGNNet, `-- / 34.03%` for MARASON, `55.32% / --` (`0.1 Da`) for MolSpecFlow, `63.95% / 44.35%` for ICEBERG 2.0 w/ CF, and `69.95% / 49.88%` for GLACIER CF.

## Training and Evaluation

- `scripts/train.py` runs Stage 1 (`PathDAG`) training and Stage 2 (`PathDAG + IsoCL`) fine-tuning on cached MassSpecGym v1.5 fragmentation graphs (`pip install -e ".[train]"`).
- `scripts/eval_massspecgym.py` reproduces spectrum similarity and candidate-retrieval evaluation (`Mass` and `Formula` tracks, `CEMix` reranking) on `MassSpecGym1.5.tsv` (`pip install -e ".[eval]"`).

## Citation

```bibtex
@unpublished{pathdag2026,
  author = {Bukhari, Habib},
  title  = {{PathDAG: Neural Simulation of Molecular Fragmentation over Directed Acyclic Graphs}},
  year   = {2026},
  note   = {Manuscript},
  url    = {https://github.com/DrHB/PathDAG}
}
```

## Acronyms & Terminology

| Acronym | Meaning |
| :--- | :--- |
| **PathDAG** | Neural Simulation of Molecular Fragmentation over Directed Acyclic Graphs |
| **DAG** | Directed Acyclic Graph |
| **MS/MS** | Tandem Mass Spectrometry |
| **GINE-GPS** | Graph Isomorphism Network with Edge features + General, Powerful, Scalable Graph Transformer |
| **FiLM** | Feature-wise Linear Modulation |
| **PathFlow** | Log-space cumulative path-support propagation along the cleavage DAG |
| **IsoCL** | Isomer-Contrastive Learning |
| **CEMix** | Collision-Energy Mixture reranking (`12, 24, 38, 55, 75 eV`) |
| **MCES@1** | Mean Maximum Common Edge Subgraph distance at rank 1 |
| **MRR@25** | Mean Reciprocal Rank truncated at rank 25 |
| **IDF** | Inverse Document Frequency peak weighting |
| **SF-LL** | Subformula Log-Likelihood (`0.5 mDa` floor in external natural-product scoring) |
| **QTOF** | Quadrupole Time-of-Flight mass analyzer |
| **CF** | Contrastively Fine-tuned (for public `GLACIER CF` checkpoint; `recovery` = continued reconstruction training) |

## License

Code and released model weights are licensed under **Apache-2.0** (see [`LICENSE`](LICENSE)). Upstream datasets (`MassSpecGym v1.5`, `CASMI 2022`, `GNPS`, `MassBank`, `MoNA`, `COCONUT`, `ChEBI`, `LIPID MAPS`, and `PubChem`) remain governed by their respective open community licenses.
