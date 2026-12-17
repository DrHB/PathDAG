# PathDAG

PathDAG simulates tandem mass spectra (MS/MS) from 2D molecular structures over contracted molecular cleavage directed acyclic graphs, propagating parent-to-child pathway weights with `PathFlow` and adding a 48-channel precursor-dependent neutral-loss and diagnostic-ion head. For candidate ranking, checkpoints can be fine-tuned with listwise Isomer-Contrastive Learning (`IsoCL`) and scored across five collision energies using Collision-Energy Mixture (`CEMix`) reranking.

## Installation

```bash
git clone https://github.com/DrHB/PathDAG.git
cd PathDAG
pip install -e .
```

## Quickstart

Python API (downloads weights from [`Asimo/PathDAG`](https://huggingface.co/Asimo/PathDAG); run `huggingface-cli login` if accessing a private repository):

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

## Pretrained Checkpoints

Weights trained on the MassSpecGym v1.5 simulation split (`99,341` `[M+H]+` spectra, `MCES >= 10` test split, `n = 9,954` test queries) are hosted at [`https://huggingface.co/Asimo/PathDAG`](https://huggingface.co/Asimo/PathDAG):

| Variant | File | Params | Cosine (`0.01 Da`) | Spectral entropy | Mass Hit@1 (Entropy / CEMix) | Formula Hit@1 (Entropy / CEMix) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `v2` | `pathdag_v2.pt` | 33.47M | 0.5950 | 0.5237 | 70.44% / 70.79% | 51.57% / 51.45% |
| `v2-isocl` | `pathdag_v2_isocl.pt` | 33.47M | 0.5862 | 0.5174 | 69.80% / 70.46% | 51.55% / 51.88% |

## Training and Evaluation

- `scripts/train.py` runs Stage 1 (`PathDAG`) training and Stage 2 (`PathDAG + IsoCL`) fine-tuning on cached MassSpecGym v1.5 fragmentation graphs (`pip install -e ".[train]"`).
- `scripts/eval_massspecgym.py` reproduces spectrum similarity and candidate-retrieval evaluation (`Mass` and `Formula` tracks, `CEMix` reranking) on `MassSpecGym1.5.tsv` (`pip install -e ".[eval]"`).

## Citation

```bibtex
@article{pathdag2026,
  title   = {PathDAG: Neural Simulation of Molecular Fragmentation over Directed Acyclic Graphs},
  author  = {PathDAG Authors},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## License

Apache-2.0. See [`LICENSE`](LICENSE).
