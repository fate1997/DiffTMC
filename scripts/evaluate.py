import os
import pathlib
from typing import Optional
from pprint import pprint
import yaml

import torch

from difftmc.data import TMCDataset
from difftmc.exp.analysis.ligand import eval_vun, extract_rdmols
from difftmc.exp.analysis.metal import get_metal_JS
from difftmc.exp.analysis.mol3d import TMCEvaluator

REPO_DIR = pathlib.Path(__file__).parent.parent


def evaluate(
    dataset: str,
    samples: str,
    dataset_distr: Optional[str] = None,
    save_name: Optional[str] = None,
    
):
    # 0. Prepare dataset and samples and save name
    if save_name is None:
        save_name = os.path.basename(samples)[:-3]
    if dataset_distr is None:
        dataset_distr = os.path.join(os.path.dirname(dataset), 'distr.pt')
    rdmol_path = os.path.join(os.path.dirname(dataset), 'rdmols.pt')
    dataset = TMCDataset.from_processed(dataset)
    dataset_with_z = []
    for data in dataset:
        data.update_atom_num('z')
        dataset_with_z.append(data)
    
    # 1. Calculate ratio-based metrics
    evaluator = TMCEvaluator()
    samples = torch.load(samples)
    ratio_metrics = evaluator.calc_ratio_metric(samples)
    
    # 2. Calculate distribution-based metrics
    if not os.path.exists(dataset_distr):
        evaluator.get_distr(
            dataset.data_list, 
            unique_atom_num=dataset.unique_atom_nums,
            save_path=dataset_distr
        )
    distr_metrics = evaluator.calc_distr_metric(
        samples, 
        train_distr_path=dataset_distr,
        unique_atom_num=dataset.unique_atom_nums
    )

    # 3. Calculate validity, uniqueness, novelty metrics
    if os.path.exists(rdmol_path):
        rdmols = torch.load(rdmol_path)
    else:
        rdmols = extract_rdmols(dataset_with_z)
        torch.save(rdmols, rdmol_path)
    vun_metrics = eval_vun(samples, rdmols)
    
    # 4. Calculate metal-based metrics
    metal_metrics = get_metal_JS(samples, dataset_with_z)
    
    metrics = {
        **ratio_metrics,
        **distr_metrics,
        **vun_metrics,
        **metal_metrics
    }
    pprint(metrics)
    
    save_path = str(REPO_DIR / 'results' / '2-metrics' / f'{save_name}.yaml')
    if save_name is not None:
        with open(save_path, 'w') as f:
            yaml.dump(metrics, f)
    
    return metrics


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, required=True)
    parser.add_argument('--samples', type=str, required=True)
    parser.add_argument('--save_name', type=str, default=None)
    args = parser.parse_args()
    
    evaluate(args.dataset, args.samples, save_name=args.save_name)