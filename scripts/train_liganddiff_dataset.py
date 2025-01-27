import argparse

from difftmc.context.util import AVAIL_CONTEXT, get_context_model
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
    parser.add_argument('--out-dir', type=str, default='results')
    parser.add_argument('--num-epochs', type=int, default=3000)
    parser.add_argument('--save-every', type=int, default=10)
    parser.add_argument('--report-every', type=int, default=100000000)
    parser.add_argument('--context', choices=AVAIL_CONTEXT.keys(), default='none')
    parser.add_argument('--prop-ids', type=int, nargs='+', default=[0])
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--remove-hydrogens', action='store_true')
    parser.add_argument('--metal', nargs='+', default=None)
    parser.add_argument('--processed-path', type=str, default='datasets/tmqm/tmQM.pt')
    parser.add_argument('--bonded-oct', action='store_true')
    return parser.parse_args()


def main():
    args = parse_args()
    
    # 1. Load dataset
    dataset = TMCDataset('datasets',
                     ['x', 'pos', 'z'], 
                    processed_path='datasets/tmqm/liganddiff_dataset.pt', 
                    force_reload=False,
                    remove_hydrogens=args.remove_hydrogens,
                    n_samples=-1,
                    metal_type=args.metal,
                    bonded_oct=args.bonded_oct
                    )
    # dataset.to_oneligand_task()
    train_loader, _, _ = dataset.get_loaders(batch_size=32, 
                                             n_train=int(len(dataset) * 0.8), 
                                             n_val=int(len(dataset) * 0.1))
    # 2. Define model
    node_distr = NodeDistr.from_dataset(dataset)
    noiser = PredefinedNoiser('polynomial', 1000, 1e-5, 2)
    context_model = get_context_model(
        args.context,
        loader=train_loader,
        prop_ids=args.prop_ids,
        device=args.device
    )
    denoiser = GVPDenoiser(
        in_node_nf=dataset.num_node_features + 1,
        context_node_nf=context_model.context_node_nf,
        hidden_nf=64,
        n_layers=5,
        attention=True,
    )
    edm = EDM(noiser, denoiser, context_model, 1000, node_distr, (1, 4, 10), dataset.unique_atom_nums)
    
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