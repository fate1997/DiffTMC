import py3Dmol
import torch

from difftmc.data.util import get_xyz_str


def visualize_traj(
    atom_nums: torch.Tensor, 
    positions: torch.Tensor,
    interval: int = 100
):
    xyz_blocks = [get_xyz_str(z, x) for z, x in zip(atom_nums, positions)]
    xyz_block = ''.join(xyz_blocks)
    
    view = py3Dmol.view(width=800, height=400)
    view.addModelsAsFrames(xyz_block, format='xyz')
    view.setStyle({'stick':{}, 'sphere':{'scale': 0.2}},)
    view.animate({'loop': 'forward', 'interval': interval})
    view.zoomTo()
    view.show()
    return view


def visualize_mol(
    atom_num: torch.Tensor,
    position: torch.Tensor,
    force: torch.Tensor = None
):
    xyz_str = get_xyz_str(atom_num, position)
    view = py3Dmol.view(width=800, height=400)
    view.addModel(xyz_str, format='xyz')
    view.setStyle({'stick':{}, 'sphere':{'scale': 0.2}},)
    
    if force is not None:
        force = force.cpu().numpy().tolist()
        position = position.cpu().numpy().tolist()
        view.setStyle({'stick':{'opacity': 0.6}, 'sphere':{'scale': 0.2}},)
        for i, (x, y, z) in enumerate(position):
            fx, fy, fz = force[i]
            view.addArrow({
                'start': {'x': x, 'y': y, 'z': z},
                'end': {'x': x + fx, 'y': y + fy, 'z': z + fz},
                'radius': 0.05,
                'color': 'red'
            })
    
    view.zoomTo()
    view.show()


def compare_traj(
    atom_nums1: torch.Tensor,
    positions1: torch.Tensor,
    atom_nums2: torch.Tensor,
    positions2: torch.Tensor,
    names: list = ['ID1', 'ID2']
):
    xyz_blocks1 = [get_xyz_str(z, x) for z, x in zip(atom_nums1, positions1)]
    xyz_blocks2 = [get_xyz_str(z, x) for z, x in zip(atom_nums2, positions2)]
    xyz_block1 = ''.join(xyz_blocks1)
    xyz_block2 = ''.join(xyz_blocks2)
    
    view = py3Dmol.view(width=800, height=400, linked=True, viewergrid=(1, 2))
    view.addModelsAsFrames(xyz_block1, format='xyz', viewer=(0, 0))
    view.addModelsAsFrames(xyz_block2, format='xyz', viewer=(0, 1))
    
    view.addLabel(names[0], {'position': {'x': 0, 'y': 5, 'z': 0}}, viewer=(0, 0))
    view.addLabel(names[1], {'position': {'x': 0, 'y': 5, 'z': 0}}, viewer=(0, 1))
    
    view.setStyle({'stick':{}, 'sphere':{'scale': 0.2}})
    view.animate({'loop': 'forward', 'interval': 125})
    view.zoomTo()
    view.show()