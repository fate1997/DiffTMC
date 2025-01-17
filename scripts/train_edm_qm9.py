import argparse

from difftmc.context.util import AVAIL_CONTEXT, get_context_model
from difftmc.data import MolDataset, QM9RDMols
from difftmc.data.distr import NodeDistr
from difftmc.denoiser import EGNNDenoiser
from difftmc.diffusion.edm.model import EDM
from difftmc.exp.train import Trainer
from difftmc.noiser import PredefinedNoiser


def parse_args():
    parser = argparse.ArgumentParser()
    
    # Training parameters
    parser.add_argument('--name', type=str, default='debug')
    parser.add_argument('--out-dir', type=str, default='results')
    parser.add_argument('--num-epochs', type=int, default=3000)
    parser.add_argument('--save-every', type=int, default=10)
    parser.add_argument('--report-every', type=int, default=100000000)
    parser.add_argument('--context', choices=AVAIL_CONTEXT.keys(), default='none')
    parser.add_argument('--prop-ids', type=int, nargs='+', default=[0])
    parser.add_argument('--device', type=str, default='cuda')
    return parser.parse_args()


def main():
    args = parse_args()
    
    # 1. Load dataset
    rdmols = QM9RDMols.load('datasets')
    dataset = MolDataset(
        rdmols, 
        ['x', 'pos', 'fully_connected_edges', 'z'], 
        processed_path='datasets/qm9.pt', 
        force_reload=True,
        remove_hydrogens=False
    )
    train_loader, _, _ = dataset.get_loaders(batch_size=64, 
                                             n_train=10000, 
                                             n_val=10000)
    # 2. Define model
    node_distr = NodeDistr.from_dataset(dataset)
    noiser = PredefinedNoiser('polynomial', 1000, 1e-5, 2)
    context_model = get_context_model(
        args.context,
        loader=train_loader,
        prop_ids=args.prop_ids,
        device=args.device
    )
    denoiser = EGNNDenoiser(
        in_node_nf=dataset.num_node_features + 2,
        context_node_nf=context_model.context_node_nf,
        hidden_nf=256,
        n_layers=9,
        attention=True,
        tanh=True,
        inv_sublayers=1,
        norm_constant=1
    )
    edm = EDM(noiser, denoiser, context_model, 1000, node_distr, (1, 4, 10))
    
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