import argparse
import os

from torch_geometric.loader import DataLoader
from omegaconf import OmegaConf

from difftmc.context.util import AVAIL_CONTEXT
from difftmc.context.base import get_context_model
from difftmc.data import TMCDataset
from difftmc.data.distr import NodeDistr
from difftmc.denoiser import GVPDenoiser
from difftmc.diffusion.edm.model import EDM
from difftmc.exp.train import Trainer
from difftmc.noiser import PredefinedNoiser


def parse_args():
    parser = argparse.ArgumentParser()
    
    # Training parameters
    parser.add_argument('--name', type=str, default='debug')
    parser.add_argument('--num-layers', type=int, default=5)
    parser.add_argument('--out-dir', type=str, default='results')
    parser.add_argument('--num-epochs', type=int, default=3000)
    parser.add_argument('--save-every', type=int, default=10)
    parser.add_argument('--report-every', type=int, default=100000000)
    parser.add_argument('--context', nargs='+', choices=AVAIL_CONTEXT.keys(), default=['none'])
    parser.add_argument('--prop', type=str, nargs='+', default=['HL_Gap'])
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--processed-dir', type=str, default='datasets/tmqm/processed')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--timesteps', type=int, default=1000)
    return parser.parse_args()


def main():
    args = parse_args()
    # 0. Save args to out_dir
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, 'config.yaml'), 'w') as f:
        OmegaConf.save(OmegaConf.create(vars(args)), f)
    
    # 1. Load dataset
    processed_path = os.path.join(args.processed_dir, 'train.pt')
    train_dataset = TMCDataset(
        root='datasets',
        feature_names=['x', 'pos', 'z'], 
        processed_path=processed_path, 
        force_reload=False,
        n_samples=-1,
    )

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    
    # 2. Define model
    noiser = PredefinedNoiser('polynomial', args.timesteps, 1e-5, 2)
    prop_ids = []
    for prop in args.prop:
        prop_ids.append(train_dataset.label_cols.index(prop))
    context_model = get_context_model(
        *args.context,
        loader=train_loader,
        prop_ids=prop_ids,
        device=args.device
    )
    denoiser = GVPDenoiser(
        in_node_nf=train_dataset.num_node_features + 1,
        context_node_nf=context_model.context_node_nf,
        hidden_nf=192,
        n_layers=args.num_layers,
        attention=True,
    )
    edm = EDM(
        noiser, 
        denoiser, 
        context_model, 
        args.timesteps, 
        (1, 4, 10), 
        train_dataset.unique_atom_nums
    )
    
    # 3. Train model
    trainer = Trainer(
        name=args.name,
        out_dir=args.out_dir,
        model=edm,
        lr=1e-4,
        num_epochs=args.num_epochs,
        save_every=args.save_every,
        ema_decay=0.9999,
        report_every=args.report_every,
        device=args.device
    )
    trainer.train(train_loader=train_loader)
    
    return trainer.model_ema


if __name__ == '__main__':
    main()