# difftmc
Diffusion models on molecule

## Install
```bash
conda install pytorch==2.2.2 pytorch-cuda=12.1 -c pytorch -c nvidia
pip install torch_geometric==2.5.3
pip install torch_scatter torch_cluster -f https://data.pyg.org/whl/torch-2.2.0+cu121.html
```

## Usage
### Train
```bash
python ./scripts/train_edm_qm9.py
```

### Sample
```python
from difftmc.diffusion import EDM

edm = EDM.from_file('path/to/model.pt')
edm.sample(
    num_samples=10, 
    xyz_folder='./results/xyz', 
    sdf_folder='./results/sdf'
)
```