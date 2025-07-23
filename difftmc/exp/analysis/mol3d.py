from typing import Dict, List

import torch
from molSimplify.Classes.ligand import ligand_breakdown
from molSimplify.Classes.mol3D import mol3D
from rdkit import Chem
from scipy.spatial.distance import jensenshannon
import numpy as np
from tqdm import tqdm
from collections import defaultdict, Counter
from rdkit.Chem import AllChem, DataStructs
from matplotlib import pyplot as plt
import seaborn as sns

from difftmc.data import TMC, TMCDataset
from difftmc.data.util import ELEMENT2NUM
from difftmc.constants import DENTICITY_LIST, SHAPE_LIST, MAX_VALENCE


def register(name):
    """A decorator that marks a function with a registration name."""
    def decorator(func):
        func._reg_name = name  # Attach the registration name to the function.
        return func
    return decorator

class RegistryMeta(type):
    """A metaclass that collects methods marked with @register into a registry."""
    def __new__(mcs, name, bases, namespace):
        # Create the new class.
        cls = super().__new__(mcs, name, bases, namespace)
        # Create a registry dictionary on the class.
        cls.registry = {}
        # Look for callables with a _reg_name attribute in the class namespace.
        for attr_name, attr in namespace.items():
            if callable(attr) and hasattr(attr, '_reg_name'):
                reg_name = attr._reg_name
                cls.registry[reg_name] = attr
        return cls


class TMCEvaluator(metaclass=RegistryMeta):
    
    def get_distr(
        self,
        data_list: List[TMC],
        names: List[str]=None,
        unique_atom_num: torch.Tensor=None,
        save_path: str=None
    ) -> Dict[str, np.array]:
        if names is None:
            names = list(self.distr_funcs.keys())
        assert set(names).issubset(set(self.distr_funcs.keys()))
        results = {}
        for name in names:
            func = self.distr_funcs[name]
            vals = defaultdict(list)
            for data in tqdm(data_list, desc=f'Calculating {name}'):
                if unique_atom_num is not None:
                    #! Change z to xz after training new model
                    data.update_atom_num('xz', unique_atom_num)
                if (data.atom_num == 0).any():
                    continue
                mol3d = data.to_mol3d()
                vals[mol3d.getAtom(0).symbol()].append(func(mol3d))

            frequency = {}
            for key, val in vals.items():
                counts = np.stack(val).sum(axis=0)
                frequency[key] = np.array(counts / counts.sum())
            results[name] = frequency
        if save_path:
            torch.save(results, save_path)
        return results
    
    def plot_distr(
        self,
        data_list: List[TMC],
        train_distr_path: str,
        name: str,
        save_path: str=None,
        unique_atom_num: torch.Tensor=None,
        figsize: tuple=(8, 6)
    ):
        sns.set_theme('talk')
        sns.set_style('white')
        distr = self.get_distr(data_list, [name], unique_atom_num)
        train_distr = torch.load(train_distr_path)[name]
        # Plotting each metal to subplots (max columns = 3)
        n_metal = len(distr[name])
        n_cols = 3
        n_row = (n_metal + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_row, n_cols, figsize=figsize)
        axes = axes.flatten()
        for i, (metal, counts) in enumerate(distr[name].items()):
            ax = axes[i]
            ax.bar(range(len(counts)), counts, alpha=0.5)
            ax.bar(range(len(train_distr[metal])), train_distr[metal], alpha=0.5)
            ax.set_xlabel("")
            if i % n_cols == 0:
                ax.set_ylabel("Frequency")  # Show label
            else:
                ax.set_ylabel("")  # Hide label
            ax.set_yticks([])  # Removes tick marks
            ax.set_yticklabels([])  # Removes tick labels
            ax.set_xticks([])  # Removes tick marks
            ax.set_xticklabels([])  # Removes tick labels
            ax.set_title(metal)
        for j in range(i + 1, len(axes)):  
            fig.delaxes(axes[j])
        title = f"{name.split('-')[1].capitalize()} Distribution"
        fig.suptitle(title, fontsize=16, fontweight="bold", y=1.05)

        # Create a single shared legend outside the subplots
        fig.legend(["Sample", "Data"], loc="lower center", bbox_to_anchor=(0.5, 0.92), ncol=2, fontsize="medium")

        # Adjust layout to fit the title and legend properly
        plt.tight_layout(rect=[0, 0, 1, 0.85])  # Leave space for title and legend
        plt.subplots_adjust(top=0.85)  # Moves the legend down slightly
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def calc_distr_metric(
        self, 
        data_list: List[TMC],
        train_distr_path: str,
        names: List[str]=None,
        unique_atom_num: torch.Tensor=None
    ) -> Dict[str, float]:
        names = list(self.distr_funcs.keys()) if names is None else names
        train_distr = torch.load(train_distr_path)
        data_distr = self.get_distr(data_list, names, unique_atom_num)
        results = {}
        for name in names:
            js_lst = []
            for metal in train_distr[name].keys():
                if metal not in data_distr[name]:
                    continue
                js = jensenshannon(train_distr[name][metal], data_distr[name][metal])
                js_lst.append(js)
            results[name] = np.mean(js_lst)
        return results
    
    def calc_ratio_metric(
        self, 
        data_list: List[TMC], 
        names: List[str]=None,
        unique_atom_num: torch.Tensor=None
    ) -> Dict[str, float]: 
        if names is None:
            names = list(self.ratio_funcs.keys())
        assert set(names).issubset(set(self.ratio_funcs.keys()))
        results = {}
        for name in names:
            func = self.ratio_funcs[name]
            counts = 0
            total = 0
            for data in tqdm(data_list, desc=f'Calculating {name}'):
                if unique_atom_num is not None:
                    data.update_atom_num('xz', unique_atom_num)
                #! Due to the Bug that I do not check all the atom symbols in Dataset
                if (data.atom_num == 0).any():
                    continue
                counts += func(data.to_mol3d())
                total += 1
            results[name] = counts / total
        return results
    
    def calc_similarity(
        self,
        data_list: List[TMC],
    ) -> float:
        """Calculate the tanimoto similarity based on ECFP between the molecules.
        """
        rdmols_ori = [data.to_rdmol(based_on='sdf') for data in data_list]
        rdmols = [rdmol for rdmol in rdmols_ori if rdmol is not None]
        print(f'RDKit valid molecules ratio: {len(rdmols) / len(rdmols_ori)}')
        fps = [AllChem.GetMorganFingerprintAsBitVect(rdmol, 4, nBits=2048) for rdmol in rdmols]
        n = len(fps)
        sim_matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(i, n):
                sim = DataStructs.TanimotoSimilarity(fps[i], fps[j])
                sim_matrix[i, j] = sim
                sim_matrix[j, i] = sim
        sim_matrix = sim_matrix[np.triu_indices(n, k=1)]
        return np.mean(sim_matrix)
    
    def calc_JSD_bond_length(
        self,
        data_list: List[TMC],
    ) -> float:
        """Calculate the Jensen-Shannon divergence based on bond length 
        distribution between reference and generated molecules.
        """
        raise NotImplementedError
    
    def calc_energy_diff(
        self,
        data_list: List[TMC],
        unique_atom_num: torch.Tensor=None
    ):
        #! This function do not work properly due to Hydrogens are not added
        energy_diff = []
        for data in data_list:
            if unique_atom_num is not None:
                data.update_atom_num('xz', unique_atom_num)
            rdmol = data.to_rdmol()
            rdmol = Chem.AddHs(rdmol)
            ff = AllChem.UFFGetMoleculeForceField(rdmol)
            energy_before = ff.CalcEnergy()
            ff.Minimize()
            energy_after = ff.CalcEnergy()
            energy_diff.append(energy_after - energy_before)
        return energy_diff
    
    @property
    def ratio_funcs(self) -> Dict[str, callable]:
        ratio_funcs = {key: value for key, value in self.registry.items() \
                       if key.startswith('ratio')}
        return ratio_funcs
    
    @property
    def distr_funcs(self) -> Dict[str, callable]:
        distr_funcs = {key: value for key, value in self.registry.items() \
                       if key.startswith('distr')}
        return distr_funcs
    
    @register('ratio-valence')
    @staticmethod
    def valence(mol3d: mol3D) -> bool:
        atom_num = np.array([ELEMENT2NUM[a.symbol()] for a in mol3d.getAtoms()])
        try:
            max_valence = np.vectorize(MAX_VALENCE.get)(atom_num[1:])
            if None in max_valence:
                return False
        except:
            return False
        mol3d.convert2OBMol()
        valence = mol3d.populateBOMatrix().sum(-1)[1:]
        return not (valence > max_valence).any()
    
    @register('ratio-unknownshape')
    @staticmethod
    def unknown_shape(mol3d: mol3D) -> bool:
        return mol3d.get_geometry_type()['geometry'] == 'unknown'

    @register('ratio-nonoverlap')
    @staticmethod
    def non_overlap(mol3d: mol3D) -> bool:
        return not mol3d.sanitycheck()[0]
    
    @register('ratio-connectivity')
    @staticmethod
    def connectivity(mol3d: mol3D) -> bool:
        frags = mol3d.getfragmentlists()
        return len(frags) == 1
        
    @register('distr-denticity')
    @staticmethod
    def calc_denticity(mol3d: mol3D) -> np.array:
        _, ligdents, _ = ligand_breakdown(mol3d)
        denticity = np.zeros(len(DENTICITY_LIST) + 1)
        num_denticity = sum(ligdents)
        try:
            denticity[DENTICITY_LIST.index(num_denticity)] = 1
        except ValueError:
            denticity[-1] = 1
        return denticity

    @register('distr-shape')
    @staticmethod
    def get_shape(mol3d: mol3D) -> str:
        shape = mol3d.get_geometry_type()['geometry']
        shape_array = np.zeros(len(SHAPE_LIST) + 1)
        try:
            shape_array[SHAPE_LIST.index(shape)] = 1
        except ValueError:
            shape_array[-1] = 1
        return shape_array