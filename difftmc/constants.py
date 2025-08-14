from typing import List
from rdkit import Chem


HAR2EV: float = 27.211386246
KCALMOL2EV: float = 0.04336414

DEGREE_CHOICE: List[int] = [0, 1, 2, 3, 4]

BOND_ORDER_MAP = [
    Chem.rdchem.BondType.UNSPECIFIED, 
    Chem.rdchem.BondType.SINGLE, 
    Chem.rdchem.BondType.DOUBLE, 
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC, 
    None
] 

# Bond lengths from:
# http://www.wiredchemist.com/chemistry/data/bond_energies_lengths.html
# http://chemistry-reference.com/tables/Bond%20Lengths%20and%20Enthalpies.pdf
SINGLE_BOND_DISTANCE = {
    1: {
        1: 74, 5: 119, 6: 109, 7: 101, 8: 96, 9: 92,
        14: 148, 15: 144, 16: 134, 17: 127, 33: 152,
        35: 141, 53: 161
    },
    5: {
        17: 175
    },
    6: {
        6: 154, 7: 147, 8: 143, 9: 135, 14: 185,
        15: 184, 16: 182, 17: 177, 35: 194, 53: 214
    },
    7: {
        7: 145, 8: 140, 9: 136, 15: 177, 16: 168,
        17: 175, 35: 214, 53: 222
    },
    8: {
        8: 148, 9: 142, 14: 163, 15: 163, 16: 151,
        17: 164, 35: 172, 53: 194
    },
    9: {
        9: 142, 14: 160, 15: 156, 16: 158, 17: 166,
        35: 178, 53: 187
    },
    14: {
        14: 233, 16: 200, 17: 202, 35: 215, 53: 243
    },
    15: {
        15: 221, 16: 210, 17: 203, 35: 222
    },
    16: {
        16: 204, 17: 207, 35: 225, 53: 234
    },
    17: {
        17: 199, 35: 214
    },
    35: {
        35: 228
    },
    53: {
        53: 266
    }
}


DOUBLE_BOND_DISTANCE = {
    6: {6: 134, 7: 129, 8: 120, 16: 160},
    7: {7: 125, 8: 121},
    8: {8: 121, 15: 150},
    15: {16: 186}
}


TRIPLE_BOND_DISTANCE = {
    6: {6: 120, 7: 116, 8: 113},
    7: {7: 110},
    8: {}
}

DENTICITY_LIST = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
SHAPE_LIST = [
    'T shape',
    'linear',
    'octahedral',
    'pentagonal bipyramidal',
    'seesaw',
    'square planar',
    'square pyramidal',
    'tetrahedral',
    'trigonal bipyramidal',
    'trigonal planar',
    'trigonal prismatic',
    'trigonal pyramidal',
    'unknown'
]

MAX_VALENCE = {
    1: 1,   # Hydrogen (H)
    5: 3,   # Boron (B) - Metalloid
    6: 4,   # Carbon (C)
    7: 5,   # Nitrogen (N)
    8: 2,   # Oxygen (O)
    9: 1,   # Fluorine (F)
    14: 4,  # Silicon (Si) - Metalloid
    15: 6,  # Phosphorus (P)
    16: 6,  # Sulfur (S)
    17: 1,  # Chlorine (Cl)
    33: 5,  # Arsenic (As) - Metalloid
    34: 6,  # Selenium (Se)
    35: 1,  # Bromine (Br)
    53: 1   # Iodine (I)
}

DEFAULT_UNIQUE_ATOM_NUMS = [
    1, 6, 7, 8, 9, 15, 16, 17, 24, 25, 26, 27, 28, 29, 30, 35, 0
]

CHARGE_CHOICES = [-1, 0, 1]