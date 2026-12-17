# PathDAG Model Card

## Model Details

- **Model family**: `PathDAG` (`PathDAG v2` and `PathDAG v2 + IsoCL`)
- **Task**: Forward tandem mass spectrometry (MS/MS) spectrum prediction from 2D molecular graphs (`SMILES`) and small-molecule candidate ranking
- **Parameters**: `33,466,386` (`33.47M`, fp32 inference checkpoints)
- **Code repository**: [`https://github.com/DrHB/PathDAG`](https://github.com/DrHB/PathDAG)
- **Manuscript (PDF)**: [`paper/PathDAG.pdf`](https://github.com/DrHB/PathDAG/blob/main/paper/PathDAG.pdf)
- **Pretrained weights**: [`https://huggingface.co/Asimo/PathDAG`](https://huggingface.co/Asimo/PathDAG)
- **License**: Apache-2.0 (code and released weights; upstream datasets remain under their respective open licenses)

### Architecture Summary

1. **Bond-descriptor molecular encoder**: 8-layer FiLM-conditioned `GINE-GPS` graph transformer (`d = 384`, 8 attention heads, shortest-path and bond-attention bias) over 8 categorical atom descriptors and 8 bond descriptors (bond order, conjugation, ring membership, minimum bond ring size, exocyclic rotatability, heteroatom polarity class, cleavage-motif class, and binned Pauling electronegativity difference), conditioned on precursor adduct, analyzer token (`Orbitrap`, `QTOF`, `unknown`), and Fourier collision-energy features.
2. **Contracted cleavage DAG and `PathFlow`**: Connected subgraphs up to cleavage depth `<= 3` and `<= 6` broken bonds are retained up to an adaptive node cap (`<= 512` nodes for `<= 35` heavy atoms; `<= 1,024` nodes for `> 35` heavy atoms) with contracted ancestor edges in sparse-CSR format. Three bidirectional DAG message-passing layers and Set-Transformer cross-attention feed `PathFlow`, which propagates learned parent-to-child pathway log-weights across depths `1..3` prior to 13 hydrogen-shift channels (`[-6H, +6H]`, masked outside valence bounds).
3. **Precursor-dependent residual head**: A 48-channel head (`480,912` parameters: 17 primary neutral losses, 15 paired neutral losses, and 16 low-mass diagnostic cations) masked by `(C, H, N, O, S, P)` elemental stoichiometry, `>= 2` remaining heavy atoms, and `40.0 < m/z < m_prec - 0.5 Da`, normalized jointly with DAG fragment channels via log-softmax.
4. **`IsoCL` and `CEMix`**: Stage 2 (`PathDAG v2 + IsoCL`) applies listwise Isomer-Contrastive Learning with pool-centered diagnostic-peak contrast and a shift-tolerant unobserved-peak penalty (`L_fal`) over training isomers and virtual same-formula decoys. At inference, five-energy Collision-Energy Mixture (`CEMix`) reranking evaluates shortlisted candidates at `12, 24, 38, 55, 75 eV`, combining spectral entropy, `+-2H` shift overlap, and exact-mass subformula log-likelihood (`max(1.5 mDa, 12 ppm)`).

## Intended Use and Limitations

### Intended Use

- Simulating positive-mode protonated (`[M+H]+`) ESI-MS/MS spectra for small molecules and natural products (`2 <= heavy atoms <= 100`) under Orbitrap HCD, QTOF CID, or unconditioned (`unknown`) collision settings.
- Reranking mass-matched or same-formula candidate structures against experimental MS/MS scans using spectral entropy similarity or five-energy `CEMix` scoring.

### Scope Boundaries and Known Limitations

- **Ionization mode and adducts**: The released `v2` checkpoints were trained strictly on `[M+H]+` spectra (`adduct_vocab = ["[M+H]+"]`). They are not validated for `[M+Na]+`, negative-mode (`[M-H]-`), electron ionization (EI), or `MS^n` trees.
- **Topological truncation and rearrangements**: Subgraph enumeration is bounded at depth `3`, `<= 6` broken bonds, and `512 / 1,024` retained nodes plus 48 predefined neutral-loss and diagnostic-ion channels. Complex skeletal rearrangements outside those channels and highly dehydrogenated low-mass breakdown products at extreme collision energies (`>100 eV`) can be missed.
- **Mechanistic interpretation**: `PathFlow` produces unconstrained pathway weights optimized for spectrum reconstruction and candidate discrimination, not locally normalized branching probabilities; predicted fragment assignments are model attributions rather than mechanistic proof.
- **Repository-scale retrieval**: Forward simulation scales linearly with candidate list size `O(|C|)` (`0.656 ms/spectrum` batched forward pass on one RTX A6000, excluding CPU graph construction and five-energy reranking) and is designed to score candidate pools (`|C| <= 256`) or shortlists produced by a fast retriever.

## Training Data and Compute Provenance

- **Primary training split**: MassSpecGym v1.5 simulation training split (`99,341` `[M+H]+` spectra; `9,734` validation spectra; `9,954` test spectra across `2,394` canonical 2D test SMILES / `2,319` planar InChIKey blocks). Every cross-split pair satisfies `MCES >= 10` bond edits with zero 2D connectivity or canonical tautomer overlap. No commercial spectral libraries (such as NIST), foundation-model weights, third-party simulator checkpoints, or bibliometric features were used.
- **Stage 2 virtual decoy pool**: `2,782,082` open biological and PubChem structures (`2,781,723` connectivity blocks across `228,505` formulas), scrubbed of all validation/test connectivity and tautomer matches and `53,533` molecules with 2,048- or 4,096-bit Morgan radius-2 Tanimoto `>= 0.70` to any validation or test molecule (maximum retained Tanimoto `0.6991`); only training-split formulas are sampled during Stage 2.
- **Compute and schedule (`1x NVIDIA RTX A6000`, PyTorch `2.8.0+cu126`)**:
  - `pathdag_v2.pt` (Stage 1): `15,000` steps from random initialization (`seed = 42`, AdamW `lr = 3e-4`, weight decay `0.01`, `500`-step warmup, EMA `0.998`, mean `78.0` spectra/step, `34.5 min`); best validation EMA checkpoint selected at step `10,000`.
  - `pathdag_v2_isocl.pt` (Stage 2): `3,500` steps warm-started from `pathdag_v2.pt` (`seed = 101`, AdamW `lr = 6e-5`, `lambda_rec = 0.74`, `lambda_fal = 0.20`, `+-4.0 eV` energy jitter across `21,063` training isomer groups, `21.9 min`); 4-snapshot SWA average across steps `{2450, 2800, 3150, 3500}`.

## Evaluation Results

### MassSpecGym v1.5 Simulation Benchmark (`MCES >= 10`, `n = 9,954`, `|C| <= 256`)

| Simulator | Ranking rule | GPU (`ms/spec`) | Cosine (`0.01 / 0.05 Da`) | JS / Entropy | Mass Hit@1 / Hit@5 / MRR | Formula Hit@1 / Hit@5 / MRR | MCES@1 (Mass / Form.) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `GLACIER recovery` | Spectral entropy | 0.432 | 0.5795 / 0.6086 | 0.5424 / 0.5061 | 68.30% / 85.25% / 0.7608 | 48.14% / 77.90% / 0.6125 | 5.73 / 3.80 |
| `GLACIER CF` | Spectral entropy | 0.430 | 0.5770 / 0.6086 | 0.5370 / 0.4492 | 66.68% / 82.98% / 0.7438 | 48.94% / 77.44% / 0.6138 | 6.29 / 3.99 |
| `GLACIER CF` | `CEMix` (5-CE) | 0.430 | 0.5770 / 0.6086 | 0.5370 / 0.4492 | 67.65% / 84.03% / 0.7532 | 49.65% / 78.49% / 0.6222 | 5.89* / 3.87* |
| **`PathDAG v2`** | Spectral entropy | 0.656 | **0.5950 / 0.6254** | **0.5585 / 0.5237** | 70.44% / 85.98% / 0.7757 | 51.57% / 77.79% / 0.6326 | 5.18 / 3.49 |
| **`PathDAG v2`** | `CEMix` (5-CE) | 0.656 | **0.5950 / 0.6254** | **0.5585 / 0.5237** | **70.79% / 86.67% / 0.7805** | 51.45% / 78.58% / 0.6335 | **5.08 / 3.48** |
| **`PathDAG v2 + IsoCL`** | Spectral entropy | 0.656 | 0.5862 / 0.6164 | 0.5490 / 0.5174 | 69.80% / 85.73% / 0.7716 | 51.55% / 78.07% / 0.6328 | 5.39 / 3.51 |
| **`PathDAG v2 + IsoCL`** | `CEMix` (5-CE) | 0.656 | 0.5862 / 0.6164 | 0.5490 / 0.5174 | 70.46% / 86.20% / 0.7773 | **51.88% / 78.59% / 0.6366** | 5.29 / **3.48** |

*\*Evaluated under nominal composite scoring. Note on statistical uncertainty: under 20,000-resample paired bootstrap tests against `GLACIER CF` (both entropy-only and matched `CEMix`), query-level (`n = 9,954`), molecule-clustered Mass Hit@1 (`2,394` molecules), and equal-molecule-weighted Formula Hit@1 99.9% CIs exclude zero for both `PathDAG v2` variants, whereas spectrum-weighted molecule-clustered Formula Hit@1 99.9% CIs widen across zero (`P = 0.0036` entropy-only; `P = 0.061` `PathDAG v2` and `P = 0.0194` `PathDAG v2 + IsoCL` under matched `CEMix`). Direct retrieval differences between `PathDAG v2 + IsoCL` and `PathDAG v2` under `CEMix` (`-0.32` Mass / `+0.43` Formula points) have 99.9% CIs spanning zero, accompanied by a `-0.0063` change in spectral entropy similarity.*

## Checkpoints and SHA-256 Digests

Hosted at [`https://huggingface.co/Asimo/PathDAG`](https://huggingface.co/Asimo/PathDAG):

| Variant | Filename | Selection | Size (bytes) | SHA-256 |
| :--- | :--- | :--- | ---: | :--- |
| `v2` | `pathdag_v2.pt` | EMA weights (`step 10,000`) | `133,987,158` | `ddf679f4a0cfce07b8b61d910f3853db12808d96a2dd87a19ed54a6b0214b7b1` |
| `v2-isocl` | `pathdag_v2_isocl.pt` | 4-snapshot SWA (`step 3,500`) | `133,989,592` | `06019101f1c027ec1cf8ffd86007bfbe270c83b1145e6ef9203f6bee5f711caf` |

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

## License

Apache-2.0 for code and released model weights (see [`LICENSE`](LICENSE)). Upstream datasets (`MassSpecGym v1.5`, `CASMI 2022`, `GNPS`, `MassBank`, `MoNA`, `COCONUT`, `ChEBI`, `LIPID MAPS`, and `PubChem`) remain subject to their respective open community licenses.
