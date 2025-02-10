from molSimplify.Classes.mol3D import mol3D
from typing import List, Dict
import torch
from rdkit import Chem


def check_shape(mol3d: mol3D, allowed_shapes: Dict[str, List[str]]) -> bool:
    shape = mol3d.get_geometry_type()[0]
    metal_idx = mol3d.findMetal(True)[0]
    metal = mol3d.getAtoms(metal_idx).symbol()
    return shape in allowed_shapes[metal]


def check_overlapping(mol3d: mol3D) -> bool:
    return mol3d.sanitycheck()


def check_connectivity(rdmol: Chem.Mol) -> bool:
    frags = Chem.GetMolFrags(rdmol, asMols=True)
    return len(frags) == 1