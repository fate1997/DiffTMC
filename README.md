# Diffusion models on Transition Metal Complexes (TMCs)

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
python ./scripts/train_gvp.py --processed-dir {$PROCESSED_DIR} --out-dir {$OUT_DIR} --timesteps 250
```

### Sample
```bash
python ./scripts/sample.py -mp {$MODEL_PATH} -sp {$SAMPLE_PATH} -bs {$BATCH_SIZE} -npd {$NUM_SAMPLE_PER_DATA} -ow {$OVERWRITE} -fnd {$FROM_NODE_DISTR}
```