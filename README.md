# MMDCG-DTA

Implementation of **Molecular Mechanics-Guided Semantic Fusion via Dynamic
Contact Graphs for Predicting Drug-Target Binding Affinity** (MMDCG-DTA).

This revision follows the v3.3 manuscript equations. It requires rebuilding
the graph caches and retraining from Stage 1. It does not establish which
code or checkpoints produced previously reported benchmark numbers.

The public entry point implements the complete three-stage curriculum described
in the paper:

1. Stage 1 learns the affinity backbone from the static 4 Å atom-contact and
   8 Å fragment–residue graphs. Bond, angle, and torsion surrogates jointly
   gate every intramolecular GAT layer, while van der Waals, electrostatic,
   and hydrogen-bond surrogates jointly gate intermolecular messages.
2. Stage 2 expands atom candidates to 8 Å and alternately trains independent
   atom and substructure Remove/Keep/Add reconstructors and the affinity model.
   Each physical contact is supervised once even though DGL represents it with
   two oppositely directed message-passing edges.
3. Stage 3 freezes both contact-scoring MLPs, recomputes their input-dependent
   soft weights on every forward pass, and fine-tunes the affinity network.

Only the main graph-construction, model, training, and test code is included.
Case-study, virtual-screening, and binding-site-analysis scripts are intentionally
excluded.

## How the equations map to the model

- Eqs. 1–10 and S1–S5. Each layer applies the gate after neighborhood softmax.
  The mechanics simulators follow the explicit SiLU formula in S1. Attention,
  message updates and bridge activations use LeakyReLU with slope 0.2. The
  contact inputs use the intramolecular encoder outputs at each hierarchy.
- Eqs. 11–16 and S6–S9. Each recurrent step runs both directions, carrying
  the reverse bridge state into the next step. Atoms share a bridge within
  their fragment or residue. Substructures share a bridge within a molecule.
  Each atom receives its own parent's projected states on both tracks.
- Eqs. 17–19 and S10. The four mean-pooled substructure streams give 256
  features. Six bonded means and three unique-pair sums give nine mechanics
  features. Separate projections supply the GRU's 64-dimensional initial
  state and single input, respectively.
- Eqs. 20–23. Each scorer takes two 64-dimensional states, distance and
  three learned interaction terms (132 inputs). Both directions use
  `p_keep + 2 * p_add`. The edge loss averages over unique pairs across
  both hierarchies. Stage 3 freezes the scorers while preserving gradients
  through their inputs.

`model.forward_with_states(batch)` returns predictions, contact diagnostics
and the final states. In Eq. 16, the returned atom state `h` supplies the
angle and torsion means. The returned atom `z` has no path to the readout
in Eqs. 17–19 or S10. Its exclusive return projection and GRU receive no
affinity gradient. The earlier intermolecular states still contribute
through the bridge exchanges and substructure pooling.

## Installation

Python 3.9 was used for the released dependency set.

```bash
python -m venv mmdcg_dta_env
source mmdcg_dta_env/bin/activate
python -m pip install -r requirements.txt
```

For CUDA training, install the PyTorch build appropriate for the local CUDA
driver before installing the remaining requirements. DGL 1.1.2 is used because
it is available from the standard Python package index; CUDA-specific DGL wheels
may instead be installed from DGL's official wheel repository.

## Data preparation

PDBbind can be obtained from the official
[PDBbind+ portal](https://www.pdbbind-plus.org.cn/). The dataset is not bundled
with this repository. Project data are available from the
[MMDCG-DTA OneDrive data folder](https://1drv.ms/f/c/dde9bb07b5712251/IgAYH4ssKiugQrHlqcRl0iYXATfNGDOfj7cRSyzFuYDVZbo).
Please ensure that all use complies with the PDBbind license and access terms.

Place PDBbind data in this layout:

```text
Data/PDBbind_dataset/
├── casf-2013/<id>/<id>_ligand.sdf and <id>_pocket.pdb
├── casf-2016/<id>/<id>_ligand.sdf and <id>_pocket.pdb
└── refined-set/<id>/<id>_ligand.sdf and <id>_pocket.pdb
```

Use one directory per original complex ID, including any that cannot be
parsed. The loader records the panel IDs before structure filtering in
`Data/casf_2013_ids.json` and `Data/casf_2016_ids.json`.

Place a PDBbind-format affinity index (ID in column 1, pK in column 4) at
`Data/INDEX_data.2016` or pass `--index-file` to the graph builder. Ensure
coverage of both panels. If their labels differ, supply a full index for
each affected panel in the same format at `Data/casf_2013_index.txt` or
`Data/casf_2016_index.txt`. These override the common index for that panel.
The graph builder stops if a valid test structure lacks an affinity label.

Run both commands from the repository root.

```bash
python -m Data.loader
python -m Data.build_graph_dataset
```

The graph builder writes exact BRICS atom-to-fragment and PDB atom-to-residue
memberships into the cache. It also writes both `atom_interaction_graph` (4 Å)
and `atom_candidate_graph` (8 Å). Caches produced by older releases must be
rebuilt; the training pipeline deliberately does not infer hierarchy memberships
with geometric K-means.

## Training and evaluation

Run all three stages:

```bash
python train.py
```

To run an individual stage, use the same data and output directory as its
predecessor. The pipeline verifies the saved split IDs before resuming.

```bash
python train.py --stage 2
python train.py --stage 3
```

All paper-level architecture and optimization settings are centralized in
`default.yaml`: batch size 16, 64-dimensional hidden states, two layers/steps,
Stage 1/2/3 learning rates of `1e-4`, `5e-5`, and `1e-4`, 32-dimensional
covalent and 64-dimensional non-covalent MLPs, and at most five Stage-2 inner
iterations with early termination when the topology-change ratio is at or below
0.01.

The training pool excludes the union of the two original test panels, even
when a test structure fails parsing. The split uses `split_seed` independently
of the training `seed`. Validation RMSE selects checkpoints. After restoring
the best Stage-3 checkpoint, the pipeline evaluates the two panels separately.

The default output directory `results/training/` contains `split_ids.json`,
three best checkpoints, and one `*_predictions.csv` and `*_test_metrics.json`
per panel (prefixes `casf_2013` and `casf_2016`). RMSE, MAE, SD and PCC use
the same examples. SD follows Eq. S13, fitting observed pK on predicted pK
with an intercept and dividing the residual sum of squares by N − 1 before
taking its square root. Undefined statistics are represented as JSON null.

For older single-Core experiments only, set `legacy_single_core: true` in
`default.yaml` before preprocessing and use `core-set/` in place of the two
CASF directories. This mode evaluates a single panel.

## Verification

The tests exercise exact atom-to-substructure mappings, 4/8 Å graph nesting,
all three intramolecular gate channels, pair-level reconstruction, group-local
cross-hierarchy broadcast, independent hierarchy/channel parameters, and
Stage-3 reconstructor freezing with upstream gradient flow. They include
direct numerical equation checks and a synthetic three-stage CPU run with
overlapping test IDs, split validation and per-panel metric checks.

```bash
python -m unittest discover -s tests -v
```

## License

This project is released under the MIT License.
