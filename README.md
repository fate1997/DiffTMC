# DiffTMC: Structure- and Property-Guided Diffusion Models for Designing Transition Metal Complexes

DiffTMC is a framework for designing transition metal complexes using structure- and property-guided diffusion models. It can generate transition metal complexes with specified structural constraints, including connectivity, coordination number, geometry shape, and symmetry. It can also generate transition metal complexes with specified property constraints.

![DiffTMC](framework.png)

## Install
```bash
# Install torch and torch_geometric
conda install pytorch==2.2.2 pytorch-cuda=12.1 -c pytorch -c nvidia
pip install torch_geometric==2.5.3
pip install torch_scatter torch_cluster -f https://data.pyg.org/whl/torch-2.2.0+cu121.html

# Install other dependencies
conda install conda-forge::openbabel
conda install -c rdkit rdkit
pip install git+https://github.com/hkneiding/HyDGL
pip install molSimplify networkx omegaconf py3Dmol 

# Install difftmc
git clone https://github.com/fate1997/DiffTMC.git
cd DiffTMC
pip install -e .
```

## Usage
### Prepare data
```bash
python ./scripts/prepare_dataset.py --remove-hydrogens --metal {$ALLOWED_METALS} --ligatom {$ALLOWED_ATOM_TYPES} --max-num-atoms {$MAXIMUM_NUM_ATOMS} --processed-dir {$PROCESSED_DIR} --n-samples -1 --task {$TASK_NAME}
```

### Train
```bash
python ./scripts/train_gvp.py --processed-dir {$PROCESSED_DIR} --out-dir {$OUT_DIR}
```

### Sample
Pretrained models:
- [HL-gap conditioned model](https://drive.google.com/file/d/1JV0_V8y2udcqLXH8HSIkEcqq2asR2yQc/view?usp=sharing)
- [Unconditional model](https://drive.google.com/file/d/1jWKmvHoGYiC3atVuxivHHePog5weslGu/view?usp=sharing)

```bash
# Without property conditioning
python ./scripts/sample.py -mp {$MODEL_PATH} -dp {$PROCESSED_DIR}/train.pt -sp {$SAMPLE_PATH} -bs {$BATCH_SIZE} -fnd -nm {$NUM_METALS} -nsm {$NUM_SAMPLES_PER_METAL}

# With HL-gap conditioning: target gaps (Hartree) drawn uniformly from [PROP_MIN, PROP_MAX]
python ./scripts/sample.py -mp {$MODEL_PATH} -dp {$PROCESSED_DIR}/train.pt -sp {$SAMPLE_PATH} -bs {$BATCH_SIZE} -fnd -nm {$NUM_METALS} -nsm {$NUM_SAMPLES_PER_METAL} -pmin {$PROP_MIN} -pmax {$PROP_MAX}
```
`-fnd` draws the metal and complex size from the training distribution in `-dp`, giving `NUM_METALS × NUM_SAMPLES_PER_METAL` samples.

Structure-guided sampling works with either model. Coordination and shape guidance also need a single metal, given as its negative atomic number in `-nm` (e.g. `-nm -26` for Fe). Guidance flags can be combined.
```bash
# Connectivity
python ./scripts/sample.py -mp {$MODEL_PATH} -dp {$PROCESSED_DIR}/train.pt -sp {$SAMPLE_PATH} -bs 1 -fnd -nm {$NUM_METALS} -nsm {$NUM_SAMPLES_PER_METAL} -cons {$CONNECTIVITY_STRENGTH}

# Coordination number
python ./scripts/sample.py -mp {$MODEL_PATH} -dp {$PROCESSED_DIR}/train.pt -sp {$SAMPLE_PATH} -bs 1 -fnd -nm -{$METAL_ATOMIC_NUM} -nsm {$NUM_SAMPLES_PER_METAL} -cn {$COORD_NUM} -coos {$COORD_STRENGTH}

# Geometry shape, e.g. 'tetrahedral', 'square planar', 'octahedral' (see difftmc/guidance/shape.py)
python ./scripts/sample.py -mp {$MODEL_PATH} -dp {$PROCESSED_DIR}/train.pt -sp {$SAMPLE_PATH} -bs 1 -fnd -nm -{$METAL_ATOMIC_NUM} -nsm {$NUM_SAMPLES_PER_METAL} -sh {$SHAPE} -shs {$SHAPE_STRENGTH} -coos {$COORD_STRENGTH}

# Point-group symmetry: C_n, D_n, C_s or C_i (e.g. C_2)
python ./scripts/sample.py -mp {$MODEL_PATH} -dp {$PROCESSED_DIR}/train.pt -sp {$SAMPLE_PATH} -bs 1 -fnd -nm {$NUM_METALS} -nsm {$NUM_SAMPLES_PER_METAL} -sg {$POINT_GROUP}
```

## Evaluation
### Structural metrics
```bash
python ./scripts/evaluate.py --dataset {$PROCESSED_DIR}/train.pt --samples {$SAMPLE_PATH} --save_name {$SAVE_NAME}
```
Reports ratio metrics (valence, shape, non-overlap, connectivity), JS distances to the training set (denticity, shape, metal–ligand distances and angles), and validity/uniqueness/novelty. Results are saved to `results/2-metrics/{$SAVE_NAME}.yaml`.

### DFT validation
Follows the tmQM protocol: GFN2-xTB geometry optimisation, then a TPSSh-D3BJ/def2-SVP single point in ORCA 6.0.1. Requires `xtb` and ORCA. Each script has a matching PBS array script (`scripts/xtb-opt.pbs`, `gap-opt.pbs`, `gap-uks.pbs`) and resumes from where it stopped.

```bash
# xTB optimisation only: energies before/after, RMSD, bond changes -> xtb_opt.csv
python ./scripts/opt_xtb.py --sample-path {$SAMPLE_PATH} --workdir {$WORKDIR}

# HOMO-LUMO gap, lowest-spin assumption (singlet/doublet) -> values.txt
python ./scripts/opt_gap.py --sample-path {$SAMPLE_PATH} --index-file {$INDEX_FILE} --workdir {$WORKDIR}

# HOMO-LUMO gap with spin-state scan + unrestricted DFT (recommended) -> states.csv, ground_state.csv
python ./scripts/uks_gap.py --sample-path {$SAMPLE_PATH} --index-file {$INDEX_FILE} --workdir {$WORKDIR}
```
Add `--nchunks N --chunk ${PBS_ARRAY_INDEX}` to split across array tasks, and run again with `--collect --workdir {$WORKDIR}` to merge the results.
