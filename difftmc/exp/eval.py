from typing import Dict, List

import torch
from molSimplify.Classes.ligand import ligand_breakdown
from molSimplify.Classes.mol3D import mol3D
from rdkit import Chem
from scipy.spatial.distance import jensenshannon
import numpy as np
from tqdm import tqdm
from collections import defaultdict, Counter

from difftmc.data import TMC, TMCDataset
from difftmc.constants import DENTICITY_LIST, SHAPE_LIST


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