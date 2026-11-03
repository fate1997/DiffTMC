"""Spin-state scan with unrestricted DFT on the gap-validation structures.

The lowest-spin assumption of scripts/opt_gap.py is replaced by an explicit
scan. For every structure and every multiplicity in the scan
(even electron count: 1, 3, 5; odd: 2, 4, 6):
  1. GFN2-xTB optimisation in that spin state (--uhf mult-1)
  2. UKS TPSSh-D3BJ/def2-SVP single point on that geometry
     (singlets: RKS followed by SCF stability analysis, restarted as UKS when
      the closed-shell solution is unstable -> broken-symmetry singlet)
The ground state is the multiplicity with the lowest DFT energy, and its gap is
reported alongside <S^2> and the energies of the other states.

Gaps (Hartree):
  gap_alpha / gap_beta : LUMO - HOMO within each spin channel
  gap                  : min(LUMO_a, LUMO_b) - max(HOMO_a, HOMO_b), i.e. the
                         smallest excitation allowed across both channels

Results: <workdir>/rows/<ds>.csv (one row per spin state); finished
structures are skipped on resubmission. Merge with --collect.
"""
import argparse
import csv
import glob
import os
import re
import shutil
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)

from opt_gap import kabsch_rmsd, read_xyz, run_xtb  # noqa: E402
from run_orca import ORCARunner                      # noqa: E402

HARTREE2KCAL = 627.509474
ART_TOL = 1e-4
FIELDS = [
    'ds', 'natoms', 'charge', 'mult', 'xtb_status', 'rmsd_A', 'E_xtb_Eh',
    'scf_status', 'unstable_restart', 'trah', 'E_dft_Eh', 'S2', 'S2_ideal',
    'homo_a', 'lumo_a', 'homo_b', 'lumo_b', 'gap_alpha', 'gap_beta', 'gap',
    'time_s',
]


class UKSRunner(ORCARunner):
    """ORCARunner with unrestricted SCF (stability analysis for singlets)."""

    # Set by run_state for the post-TRAH canonicalisation restart:
    # (path to converged .gbw, whether that wavefunction is unrestricted).
    moread: tuple[str, bool] | None = None

    def prepare_inp(self, name, xyz_path, charge=0, multiplicity=1):
        inp_path = os.path.join(self.workdir, name, 'orca.in')
        lot = f'{self.functional} {self.dispersion} {self.basis} {self.grid}'
        extra = ''
        if self.moread is not None:
            # Re-diagonalise the converged Fock matrix without level shift or
            # TRAH so the printed virtual energies are the canonical ones.
            gbw, unrestricted = self.moread
            ref = 'UKS ' if unrestricted else ''
            lot += ' MORead NoTRAH'
            scf = '  Shift Shift 0.0 ErrOff 0.0 end\n'
            extra = f'%moinp "{gbw}"\n'
        elif multiplicity == 1:
            ref = ''   # RKS first; the stability analysis decides
            scf = ('  STABPerform true\n'
                   '  STABRestartUHFifUnstable true\n')
        else:
            ref, scf = 'UKS ', ''
        with open(inp_path, 'w') as f:
            f.write(f'! {ref}{lot} {self.jobtype} {self.converge_threshold}\n{extra}\n')
            f.write(f'%scf\n  MaxIter {self.scf_maxiter}\n{scf}end\n\n')
            f.write(f'%pal\n  nproc {self.nprocs}\nend\n\n')
            f.write(f'%base "{name}"\n\n')
            f.write(f'* xyzfile {charge} {multiplicity} {xyz_path}\n')
        return inp_path


def parse_orca(out_path: str) -> dict:
    """Energy, <S^2> and frontier orbitals from the last printout."""
    text = open(out_path).read()
    res = {'scf_status': 'OK' if 'ORCA TERMINATED NORMALLY' in text else 'FAILED'}
    if 'SCF NOT CONVERGED' in text:
        res['scf_status'] = 'NOCONV'
    # Singlets only: 1 if the RKS solution was unstable and ORCA restarted as UKS.
    stab = re.findall(r'stability analysis shows that the wavefunction is (\w+)', text)
    res['unstable_restart'] = int(bool(stab) and stab[0] != 'stable')
    # Auto-TRAH runs can print a level-shifted LUMO (gap pinned at 0.1 Eh).
    res['trah'] = int('Leaving SCF to start the TRAH' in text)
    e = re.findall(r'FINAL SINGLE POINT ENERGY\s+(\S+)', text)
    res['E_dft_Eh'] = float(e[-1]) if e else None
    s2 = re.findall(r'Expectation value of <S\*\*2>\s*:\s*(\S+)', text)
    s2i = re.findall(r'Ideal value S\*\(S\+1\) for S=\S+\s*:\s*(\S+)', text)
    res['S2'] = float(s2[-1]) if s2 else 0.0
    res['S2_ideal'] = float(s2i[-1]) if s2i else 0.0

    # Last ORBITAL ENERGIES block: one table (RKS) or SPIN UP + SPIN DOWN (UKS).
    block = text.split('ORBITAL ENERGIES')[-1]
    tables, cur = [], None
    for line in block.splitlines():
        if 'NO   OCC' in line:
            cur = []
            tables.append(cur)
            continue
        if cur is None:
            continue
        p = line.split()
        if len(p) == 4 and p[0].isdigit():
            cur.append((float(p[1]), float(p[2])))
        elif cur:
            cur = None
            if len(tables) == 2:
                break
    if not tables:
        return res
    chans = tables if len(tables) == 2 else tables * 2
    for tag, tab in zip('ab', chans):
        occ = [e for o, e in tab if o > 0.1]
        vir = [e for o, e in tab if o <= 0.1]
        res[f'homo_{tag}'] = occ[-1] if occ else float('-inf')
        res[f'lumo_{tag}'] = vir[0]
    res['gap_alpha'] = res['lumo_a'] - res['homo_a']
    res['gap_beta'] = (res['lumo_b'] - res['homo_b']) if res['homo_b'] > float('-inf') else float('inf')
    res['gap'] = min(res['lumo_a'], res['lumo_b']) - max(res['homo_a'], res['homo_b'])
    return res


def charge_and_parity(sample) -> tuple[int, int]:
    sumZ = int(sample.atom_num.sum().item())
    charge = int(round(sample.y.flatten()[-1].item()))
    return charge, (sumZ - charge) % 2


def run_state(sample, ds, mult, workdir, runner, args) -> dict:
    charge, _ = charge_and_parity(sample)
    name = f'{ds}-m{mult}'
    xtb_dir = os.path.join(workdir, 'xtb', name)
    os.makedirs(xtb_dir, exist_ok=True)
    init_xyz = os.path.join(xtb_dir, 'init.xyz')
    sample.write(init_xyz)

    t0 = time.time()
    row = dict.fromkeys(FIELDS, '')
    row.update(ds=ds, natoms=sample.atom_num.numel(), charge=charge, mult=mult)
    status, opt_xyz, e_xtb = run_xtb(init_xyz, xtb_dir, charge, mult,
                                     args.n_cpu, args.opt_level)
    row['xtb_status'] = status
    if status == 'FAILED':
        row['scf_status'] = 'SKIPPED'
        return row
    sp_xyz = os.path.join(xtb_dir, 'opt.xyz')
    shutil.copy(opt_xyz, sp_xyz)
    row['E_xtb_Eh'] = f'{e_xtb:.8f}'
    row['rmsd_A'] = f'{kabsch_rmsd(read_xyz(init_xyz)[1], read_xyz(sp_xyz)[1]):.4f}'

    out = runner.run(sp_xyz, name=name, charge=charge, multiplicity=mult)
    res = parse_orca(out)
    if res['trah'] and res['scf_status'] == 'OK':
        # Orbital energies printed after Auto-TRAH are not canonical (the
        # LUMO is pinned 0.1 Eh above the HOMO); re-diagonalise once.
        gbw = os.path.join(runner.workdir, name, f'{name}.gbw')
        runner.moread = (gbw, mult > 1 or bool(res['unstable_restart']))
        try:
            out2 = runner.run(sp_xyz, name=f'{name}-canon', charge=charge, multiplicity=mult)
        finally:
            runner.moread = None
        res2 = parse_orca(out2)
        if res2['scf_status'] == 'OK':
            res2.update(trah=1, unstable_restart=res['unstable_restart'])
            res = res2
        else:
            res['scf_status'] = 'CANON_FAILED'
    for k, v in res.items():
        row[k] = f'{v:.6f}' if isinstance(v, float) else v
    row['time_s'] = f'{time.time() - t0:.0f}'
    return row


def collect(workdir: str, ref_values: str):
    rows = []
    for fn in glob.glob(os.path.join(workdir, 'rows', '*.csv')):
        with open(fn) as f:
            rows.extend(csv.DictReader(f))
    rows.sort(key=lambda r: (int(r['ds']), int(r['mult'])))
    with open(os.path.join(workdir, 'states.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    ref = {}
    if ref_values and os.path.exists(ref_values):
        for line in open(ref_values):
            if line.strip() and not line.startswith('#'):
                p = line.split()
                ref[int(p[0])] = (float(p[8]), p[9])

    by_ds = {}
    for r in rows:
        if r['scf_status'] == 'OK' and r['E_dft_Eh']:
            by_ds.setdefault(int(r['ds']), []).append(r)
    gfields = ['ds', 'natoms', 'charge', 'ground_mult', 'S2', 'S2_ideal',
               'unstable_restart', 'gap', 'gap_alpha', 'gap_beta', 'flag',
               'dE_lowspin_kcal', 'E_by_mult_kcal', 'gap_lowspin_prev', 'flag_prev']
    out_rows = []
    for ds in sorted(by_ds):
        st = sorted(by_ds[ds], key=lambda r: float(r['E_dft_Eh']))
        g = st[0]
        e0 = float(g['E_dft_Eh'])
        low = min(by_ds[ds], key=lambda r: int(r['mult']))
        gap = float(g['gap'])
        art = any(abs(float(g[k]) - 0.1) < ART_TOL for k in ('gap_alpha', 'gap_beta'))
        prev = ref.get(ds, (float('nan'), '-'))
        out_rows.append(dict(
            ds=ds, natoms=g['natoms'], charge=g['charge'], ground_mult=g['mult'],
            S2=g['S2'], S2_ideal=g['S2_ideal'], unstable_restart=g['unstable_restart'],
            gap=f'{gap:.6f}', gap_alpha=g['gap_alpha'], gap_beta=g['gap_beta'],
            flag='ART' if art else 'OK',
            dE_lowspin_kcal=f"{(float(low['E_dft_Eh']) - e0) * HARTREE2KCAL:.2f}",
            E_by_mult_kcal=' '.join(
                f"{r['mult']}:{(float(r['E_dft_Eh']) - e0) * HARTREE2KCAL:.1f}"
                for r in sorted(by_ds[ds], key=lambda r: int(r['mult']))),
            gap_lowspin_prev=f'{prev[0]:.6f}', flag_prev=prev[1],
        ))
    with open(os.path.join(workdir, 'ground_state.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=gfields)
        w.writeheader()
        w.writerows(out_rows)

    print(f'{len(rows)} state rows, {len(out_rows)} structures with a ground state')
    from collections import Counter
    print('ground multiplicity:', dict(Counter(int(r['ground_mult']) for r in out_rows)))
    print('scf status:', dict(Counter(r['scf_status'] for r in rows)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sample-path', default='./results/samples/charge-gap-max0.05.pt')
    ap.add_argument('--workdir', default='./orca-runs-rerun/gap-uks/')
    ap.add_argument('--index-file', default='./results/gap-final/values.txt')
    ap.add_argument('--ref-values', default='./orca-runs-rerun/gap-opt/values.txt',
                    help='low-spin results (opt_gap.py) to compare against')
    ap.add_argument('--indices', type=int, nargs='*')
    ap.add_argument('--n-states', type=int, default=3,
                    help='number of multiplicities scanned (1,3,5 / 2,4,6 for 3)')
    ap.add_argument('--n-cpu', type=int, default=16)
    ap.add_argument('--nchunks', type=int, default=1)
    ap.add_argument('--chunk', type=int, default=0)
    ap.add_argument('--opt-level', default='normal')
    ap.add_argument('--collect', action='store_true')
    args = ap.parse_args()

    workdir = os.path.abspath(args.workdir)
    os.makedirs(os.path.join(workdir, 'rows'), exist_ok=True)
    if args.collect:
        collect(workdir, args.ref_values)
        return

    import torch
    samples = torch.load(args.sample_path, map_location='cpu')
    if args.indices:
        ds_list = list(args.indices)
    else:
        ds_list = sorted({int(l.split()[1]) for l in open(args.index_file)
                          if l.strip() and not l.startswith('#')})
    ds_list.sort(key=lambda ds: samples[ds].atom_num.numel())
    mine = [ds for k, ds in enumerate(ds_list) if k % args.nchunks == args.chunk]
    mine = [ds for ds in mine
            if not os.path.exists(os.path.join(workdir, 'rows', f'{ds}.csv'))]
    print(f'[chunk {args.chunk}/{args.nchunks}] {len(mine)} structures: {mine}', flush=True)

    runner = UKSRunner(nprocs=args.n_cpu, workdir=workdir)
    for ds in mine:
        _, parity = charge_and_parity(samples[ds])
        mults = [1 + parity + 2 * k for k in range(args.n_states)]
        rows = []
        for mult in mults:
            row = run_state(samples[ds], ds, mult, workdir, runner, args)
            rows.append(row)
            print(f"[ds {ds} m{mult}] xtb={row['xtb_status']} scf={row['scf_status']} "
                  f"E={row['E_dft_Eh']} S2={row['S2']} gap={row['gap']} ({row['time_s']} s)",
                  flush=True)
        # Written only once all states are done, so a killed job redoes the structure.
        tmp = os.path.join(workdir, 'rows', f'{ds}.csv.tmp')
        with open(tmp, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, os.path.join(workdir, 'rows', f'{ds}.csv'))


if __name__ == '__main__':
    main()
