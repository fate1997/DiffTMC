from typing import List

from rdkit import Chem
from tqdm import tqdm

from difftmc.data import TMC


def extract_rdmols(dataset: List[TMC]):
    tmc_repr = []
    for data in tqdm(dataset, desc='Extracting RDKit molecules'):
        rdmols = data.extract_ligands()
        if None in rdmols:
            tmc_repr.append(None)
        else:
            smiles = [Chem.MolToSmiles(rdmol) for rdmol in rdmols]
            smiles = sorted(smiles)
            tmc_repr.append('|'.join(smiles) + f'|{int(data.atom_num[0].item())}')
    return tmc_repr


def eval_vun(
    sample_dataset: List[TMC],
    train_dataset: List[TMC] | List[Chem.Mol],
) -> dict:
    sample_tmc = extract_rdmols(sample_dataset)
    if isinstance(train_dataset[0], TMC):
        train_tmc = extract_rdmols(train_dataset)
    else:
        train_tmc = train_dataset
    
    # Validity
    validity = [tmc is not None for tmc in sample_tmc]
    validity = sum(validity) / len(validity)
    
    # Uniqueness
    uniqueness = len(set(sample_tmc)) / len(sample_tmc)
    
    # Novelty
    novelty = len(set(sample_tmc) - set(train_tmc)) / len(sample_tmc)
    
    return {
        'validity': validity,
        'uniqueness': uniqueness,
        'novelty': novelty
    }