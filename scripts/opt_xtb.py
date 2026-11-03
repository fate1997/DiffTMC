"""GFN2-xTB geometry optimisation of a sample set (tmQM geometry protocol).

For every sample, records the xTB energy of the generated geometry (first
frame of the optimisation trajectory) and of the optimised geometry, the
Kabsch RMSD between them, covalent-radius bond changes, the number of
disconnected fragments, and the metal coordination number before/after.

Charge is taken from the last label column (y[-1]); for sample sets generated
without property conditioning this is 0. Multiplicity is the lowest
parity-consistent spin (singlet for even, doublet for odd electron count).

Results go to <workdir>/rows/chunk_<k>.csv (one file per array task, so tasks
never share a file); finished samples are skipped on resubmission. Merge with
    python scripts/opt_xtb.py --collect --workdir ...
"""
import argparse
import csv
import glob
import os
import shutil
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from opt_gap import bonds, kabsch_rmsd, read_xyz, run_xtb  # noqa: E402

# Element order of the one-hot `x[:, :16]` for the specified-H datasets
# (prepare_dataset.py --metal Cr..Zn --ligatom H C N O F P S Cl Br, sorted by Z).
UNIQUE_ATOM_NUMS = [1, 6, 7, 8, 9, 15, 16, 17, 24, 25, 26, 27, 28, 29, 30, 35]
METALS = set(range(21, 31)) | set(range(39, 49)) | set(range(72, 81)) | {57}
HARTREE2KCAL = 627.509474

FIELDS = [
    'idx', 'natoms', 'metal', 'charge', 'mult', 'xtb_status',
    'E_init_Eh', 'E_opt_Eh', 'dE_kcal_mol', 'rmsd_A',
    'bonds_broken', 'bonds_formed', 'n_frag_init', 'n_frag_opt',
    'metal_CN_init', 'metal_CN_opt', 'n_opt_steps', 'time_s',
]


def fix_atom_nums(sample) -> None:
    """Restore element numbers from the one-hot when atom_num is 0 (metal)."""
    z = sample.atom_num.clone()
    bad = z <= 0
    if bad.any():
        oh = sample.x[:, :len(UNIQUE_ATOM_NUMS)].argmax(1)
        z[bad] = torch.tensor([UNIQUE_ATOM_NUMS[i] for i in oh[bad].tolist()],
                              dtype=z.dtype)
        sample.atom_num = z


def n_fragments(n: int, bond_set: set[tuple[int, int]]) -> int:
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, j in bond_set:
        parent[find(i)] = find(j)
    return len({find(i) for i in range(n)})


def metal_cn(zs, bond_set) -> int:
    m = [i for i, z in enumerate(zs) if z in METALS]
    if not m:
        return -1
    return sum(1 for i, j in bond_set if i == m[0] or j == m[0])


def read_traj_energies(log_path: str) -> list[float]:
    energies = []
    with open(log_path) as f:
        for line in f:
            if line.lstrip().startswith('energy:'):
                energies.append(float(line.split()[1]))
    return energies


def run_one(sample, idx: int, workdir: str, args) -> dict:
    fix_atom_nums(sample)
    job_dir = os.path.join(workdir, 'jobs', str(idx))
    if os.path.isdir(job_dir):
        shutil.rmtree(job_dir)   # stale partial run
    os.makedirs(job_dir)
    init_xyz = os.path.join(job_dir, 'init.xyz')
    sample.write(init_xyz)

    zs = [int(z) for z in sample.atom_num.tolist()]
    charge = int(round(sample.y.flatten()[-1].item())) if sample.y is not None else 0
    mult = 1 if (sum(zs) - charge) % 2 == 0 else 2
    metal = next((z for z in zs if z in METALS), -1)

    t0 = time.time()
    status, opt_xyz, e_opt = run_xtb(init_xyz, job_dir, charge, mult,
                                     args.n_cpu, args.opt_level)
    row = dict.fromkeys(FIELDS, '')
    row.update(idx=idx, natoms=len(zs), metal=metal, charge=charge, mult=mult,
               xtb_status=status)

    log = os.path.join(job_dir, 'xtbopt.log')
    traj_e = read_traj_energies(log) if os.path.exists(log) else []
    if traj_e:
        row['E_init_Eh'] = f'{traj_e[0]:.8f}'
        row['n_opt_steps'] = len(traj_e)
        if e_opt is None:
            # Unconverged runs print no final summary; use the last step.
            e_opt = traj_e[-1]
    if status != 'FAILED' and e_opt is not None:
        _, p0 = read_xyz(init_xyz)
        z1, p1 = read_xyz(opt_xyz)
        b0, b1 = bonds(zs, p0), bonds(z1, p1)
        row.update(
            E_opt_Eh=f'{e_opt:.8f}',
            rmsd_A=f'{kabsch_rmsd(p0, p1):.4f}',
            bonds_broken=len(b0 - b1), bonds_formed=len(b1 - b0),
            n_frag_init=n_fragments(len(zs), b0), n_frag_opt=n_fragments(len(zs), b1),
            metal_CN_init=metal_cn(zs, b0), metal_CN_opt=metal_cn(z1, b1),
        )
        if traj_e:
            row['dE_kcal_mol'] = f'{(e_opt - traj_e[0]) * HARTREE2KCAL:.3f}'
        shutil.copy(opt_xyz, os.path.join(job_dir, 'opt.xyz'))
    row['time_s'] = f'{time.time() - t0:.1f}'

    # Keep only what is needed: geometries and the xtb output.
    keep = {'init.xyz', 'opt.xyz', 'xtb.out', 'xtb.err'}
    for fn in os.listdir(job_dir):
        if fn not in keep:
            p = os.path.join(job_dir, fn)
            shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
    return row


def collect(workdir: str):
    rows = []
    for fn in sorted(glob.glob(os.path.join(workdir, 'rows', 'chunk_*.csv'))):
        with open(fn) as f:
            rows.extend(csv.DictReader(f))
    rows.sort(key=lambda r: int(r['idx']))
    out = os.path.join(workdir, 'xtb_opt.csv')
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    st = [r['xtb_status'] for r in rows]
    print(f'{len(rows)} rows -> {out}')
    print({s: st.count(s) for s in sorted(set(st))})
    ok = [r for r in rows if r['xtb_status'] != 'FAILED']
    if ok:
        rmsd = np.array([float(r['rmsd_A']) for r in ok])
        de = np.array([float(r['dE_kcal_mol']) for r in ok if r['dE_kcal_mol']])
        nb = np.array([int(r['bonds_broken']) + int(r['bonds_formed']) for r in ok])
        print(f'RMSD median {np.median(rmsd):.3f} A, mean {rmsd.mean():.3f} A; '
              f'dE median {np.median(de):.1f} kcal/mol; '
              f'no bond change: {(nb == 0).mean():.1%}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sample-path',
                    default='./results/samples_specified-H-woProperty.pt')
    ap.add_argument('--workdir', default='./orca-runs-rerun/xtb-opt-specified-H/')
    ap.add_argument('--indices', type=int, nargs='*')
    ap.add_argument('--n-cpu', type=int, default=8)
    ap.add_argument('--nchunks', type=int, default=1)
    ap.add_argument('--chunk', type=int, default=0)
    ap.add_argument('--opt-level', default='normal')
    ap.add_argument('--collect', action='store_true')
    args = ap.parse_args()

    workdir = os.path.abspath(args.workdir)
    os.makedirs(os.path.join(workdir, 'rows'), exist_ok=True)
    if args.collect:
        collect(workdir)
        return

    samples = torch.load(args.sample_path, map_location='cpu')
    idx = list(args.indices) if args.indices else list(range(len(samples)))
    idx.sort(key=lambda i: samples[i].atom_num.numel())
    mine = [i for k, i in enumerate(idx) if k % args.nchunks == args.chunk]

    out_csv = os.path.join(workdir, 'rows', f'chunk_{args.chunk:03d}.csv')
    done = set()
    if os.path.exists(out_csv):
        with open(out_csv) as f:
            done = {int(r['idx']) for r in csv.DictReader(f)}
    mine = [i for i in mine if i not in done]
    print(f'[chunk {args.chunk}/{args.nchunks}] {len(mine)} to run, {len(done)} done',
          flush=True)

    new_file = not os.path.exists(out_csv)
    with open(out_csv, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for i in mine:
            row = run_one(samples[i], i, workdir, args)
            w.writerow(row)
            f.flush()
            print(f"[{i}] {row['xtb_status']} natoms={row['natoms']} "
                  f"rmsd={row['rmsd_A']} dE={row['dE_kcal_mol']} ({row['time_s']} s)",
                  flush=True)


if __name__ == '__main__':
    import torch
    main()
