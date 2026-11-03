"""HOMO-LUMO gaps on GFN2-xTB-optimised geometries (tmQM protocol).

tmQM obtains geometries by GFN2-xTB optimisation and then runs a
TPSSh-D3BJ/def2-SVP single point on them. The earlier validation
(scripts/recompute_gap.py, results/gap-final/) ran the single point directly
on the generated geometries; this script inserts the xTB optimisation step so
the two can be compared on the same structures.

Per structure:
  1. write the generated geometry (<workdir>/<ds>/init.xyz)
  2. xtb --gfn 2 --opt <level> --chrg q --uhf (mult-1)  -> xtbopt.xyz
  3. ORCA TPSSh D3BJ def2-SVP single point on xtbopt.xyz (ORCARunner defaults)
  4. write <workdir>/gaps/<ds>.txt

Charge / multiplicity follow scripts/recompute_gap.py (charge = y[-1],
lowest parity-consistent spin). Structures already finished are skipped, so
the job can simply be resubmitted after a walltime kill.

Collect results afterwards with:  python scripts/opt_gap.py --collect --workdir ...
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)   # for `difftmc`
sys.path.insert(0, _HERE)   # for `run_orca`, `recompute_gap`

# Covalent radii (Angstrom, Cordero 2008) for the connectivity sanity check.
_COV_RAD = {
    1: 0.31, 5: 0.84, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57, 14: 1.11, 15: 1.07,
    16: 1.05, 17: 1.02, 33: 1.19, 34: 1.20, 35: 1.20, 53: 1.39,
    21: 1.70, 22: 1.60, 23: 1.53, 24: 1.39, 25: 1.39, 26: 1.32, 27: 1.26,
    28: 1.24, 29: 1.32, 30: 1.22, 39: 1.90, 40: 1.75, 41: 1.64, 42: 1.54,
    43: 1.47, 44: 1.46, 45: 1.42, 46: 1.39, 47: 1.45, 48: 1.44, 57: 2.07,
    72: 1.75, 73: 1.70, 74: 1.62, 75: 1.51, 76: 1.44, 77: 1.41, 78: 1.36,
    79: 1.36, 80: 1.32,
}
_SYM2Z = {
    'H': 1, 'B': 5, 'C': 6, 'N': 7, 'O': 8, 'F': 9, 'Si': 14, 'P': 15, 'S': 16,
    'Cl': 17, 'As': 33, 'Se': 34, 'Br': 35, 'I': 53, 'Sc': 21, 'Ti': 22,
    'V': 23, 'Cr': 24, 'Mn': 25, 'Fe': 26, 'Co': 27, 'Ni': 28, 'Cu': 29,
    'Zn': 30, 'Y': 39, 'Zr': 40, 'Nb': 41, 'Mo': 42, 'Tc': 43, 'Ru': 44,
    'Rh': 45, 'Pd': 46, 'Ag': 47, 'Cd': 48, 'La': 57, 'Hf': 72, 'Ta': 73,
    'W': 74, 'Re': 75, 'Os': 76, 'Ir': 77, 'Pt': 78, 'Au': 79, 'Hg': 80,
}


def read_xyz(path: str) -> tuple[list[int], np.ndarray]:
    with open(path) as f:
        lines = f.read().splitlines()
    n = int(lines[0])
    zs, pos = [], []
    for line in lines[2:2 + n]:
        sym, x, y, z = line.split()[:4]
        zs.append(int(sym) if sym.isdigit() else _SYM2Z[sym.capitalize()])
        pos.append([float(x), float(y), float(z)])
    return zs, np.array(pos)


def bonds(zs: list[int], pos: np.ndarray, tol: float = 1.2) -> set[tuple[int, int]]:
    r = np.array([_COV_RAD.get(z, 1.5) for z in zs])
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    i, j = np.where(np.triu(d < tol * (r[:, None] + r[None]), k=1))
    return set(zip(i.tolist(), j.tolist()))


def kabsch_rmsd(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean(0)
    b = b - b.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    rot = u @ np.diag([1.0, 1.0, d]) @ vt
    return float(np.sqrt(((a @ rot - b) ** 2).sum(1).mean()))


def run_xtb(
    init_xyz: str, job_dir: str, charge: int, mult: int,
    nprocs: int, opt_level: str,
) -> tuple[str, str, float | None]:
    """Return (status, path_to_final_xyz, xtb_total_energy)."""
    xtb_exe = shutil.which('xtb') or 'xtb'
    cmd = (
        f'ulimit -s unlimited; {xtb_exe} {os.path.basename(init_xyz)} --gfn 2 '
        f'--opt {opt_level} --chrg {charge} --uhf {mult - 1} -P {nprocs} '
        f'> xtb.out 2> xtb.err'
    )
    env = os.environ.copy()
    env['OMP_NUM_THREADS'] = f'{nprocs},1'
    env['OMP_STACKSIZE'] = '4G'
    env['OMP_MAX_ACTIVE_LEVELS'] = '1'
    subprocess.run(cmd, shell=True, env=env, cwd=job_dir)

    opt_xyz = os.path.join(job_dir, 'xtbopt.xyz')
    if os.path.exists(os.path.join(job_dir, '.xtboptok')) and os.path.exists(opt_xyz):
        status = 'CONV'
    elif os.path.exists(os.path.join(job_dir, 'xtbopt.log')):
        # Optimisation stopped early. xtb 6.5's xtblast.xyz holds the *initial*
        # geometry, so take the last frame of the trajectory instead.
        with open(os.path.join(job_dir, 'xtbopt.log')) as f:
            lines = f.read().splitlines()
        n = int(lines[0])
        n_frames = len(lines) // (n + 2)
        if n_frames == 0:
            return 'FAILED', '', None
        last = lines[(n_frames - 1) * (n + 2):n_frames * (n + 2)]
        status, opt_xyz = 'NOCONV', os.path.join(job_dir, 'xtblastframe.xyz')
        with open(opt_xyz, 'w') as f:
            f.write('\n'.join(last) + '\n')
        return status, opt_xyz, float(last[1].split()[1])
    else:
        return 'FAILED', '', None

    energy = None
    with open(os.path.join(job_dir, 'xtb.out')) as f:
        for line in f:
            if 'TOTAL ENERGY' in line:
                energy = float(line.split()[3])
    return status, opt_xyz, energy


def run_one(sample, ds: int, workdir: str, runner, args) -> str:
    from recompute_gap import charge_and_multiplicity

    job_dir = os.path.join(workdir, str(ds))
    os.makedirs(job_dir, exist_ok=True)
    init_xyz = os.path.join(job_dir, 'init.xyz')
    sample.write(init_xyz)
    charge, mult = charge_and_multiplicity(sample)
    natoms = sample.atom_num.numel()
    print(f'[ds {ds}] natoms={natoms} charge={charge} mult={mult}', flush=True)

    t0 = time.time()
    status, opt_xyz, e_xtb = run_xtb(
        init_xyz, job_dir, charge, mult, args.n_cpu, args.opt_level
    )
    t_xtb = time.time() - t0
    print(f'[ds {ds}] xtb {status} E={e_xtb} ({t_xtb:.0f} s)', flush=True)

    rmsd, n_broken, n_formed = float('nan'), -1, -1
    gap_a = gap_b = None
    if status != 'FAILED':
        z0, p0 = read_xyz(init_xyz)
        z1, p1 = read_xyz(opt_xyz)
        rmsd = kabsch_rmsd(p0, p1)
        b0, b1 = bonds(z0, p0), bonds(z1, p1)
        n_broken, n_formed = len(b0 - b1), len(b1 - b0)
        print(f'[ds {ds}] RMSD={rmsd:.3f} A, bonds broken={n_broken} formed={n_formed}',
              flush=True)
        if status == 'CONV' or not args.skip_noconv:
            # ORCA reads the xyz by path when the job starts; give it a stable copy.
            sp_xyz = os.path.join(job_dir, 'opt.xyz')
            shutil.copy(opt_xyz, sp_xyz)
            gap_a, gap_b = runner.cal_hl_gap(
                sp_xyz, name=f'{ds}-sp', charge=charge, multiplicity=mult
            )

    fmt = lambda g: 'FAILED' if g is None else f'{g:.6f}'  # noqa: E731
    line = (f'{ds} {natoms} {charge} {mult} {status} {rmsd:.4f} {n_broken} {n_formed} '
            f'{fmt(gap_a)} {fmt(gap_b)}\n')
    with open(os.path.join(workdir, 'gaps', f'{ds}.txt'), 'w') as f:
        f.write(line)
    print(f'[ds {ds}] gap_a={gap_a} gap_b={gap_b} ({time.time() - t0:.0f} s total)', flush=True)
    return line


def collect(workdir: str, ref_values: str, out_path: str, art_tol: float = 1e-4):
    """Merge per-structure gap files and compare with the unoptimised SP gaps."""
    ref = {}
    if ref_values and os.path.exists(ref_values):
        for line in open(ref_values):
            if line.startswith('#') or not line.strip():
                continue
            p = line.split()
            ref[int(p[1])] = (float(p[8]), p[9])

    rows = []
    gaps_dir = os.path.join(workdir, 'gaps')
    for fn in sorted(os.listdir(gaps_dir), key=lambda s: int(s.split('.')[0])):
        p = open(os.path.join(gaps_dir, fn)).read().split()
        ds = int(p[0])
        if 'FAILED' in p[8:10]:
            gap, flag = float('nan'), 'FAIL'
        else:
            gap = min(float(p[8]), float(p[9]))
            flag = 'ART' if abs(gap - 0.1) < art_tol else 'OK'
        if p[4] != 'CONV' and flag == 'OK':
            flag = p[4]
        r_gap, r_flag = ref.get(ds, (float('nan'), '-'))
        rows.append((ds, *p[1:8], gap, flag, r_gap, r_flag))

    with open(out_path, 'w') as f:
        f.write('# HOMO-LUMO gaps on GFN2-xTB-optimised geometries (tmQM protocol)\n')
        f.write('# SP level: TPSSh/def2-SVP/D3BJ DefGrid3 TightSCF; gaps in Hartree\n')
        f.write('# flag: OK | ART (gap pinned ~0.1 Eh, level-shift artifact) | NOCONV (xtb) | FAIL\n')
        f.write('# rmsd: init vs xtb geometry (A); broken/formed: covalent-radius bond changes\n')
        f.write('# ds natoms charge mult xtb rmsd broken formed gap_opt flag gap_noopt flag_noopt\n')
        for r in rows:
            f.write('{:4d} {:>4} {:>3} {:>2} {:>6} {:>7} {:>3} {:>3} {:9.6f} {:>6} {:9.6f} {:>4}\n'
                    .format(*r))

    ok = [r for r in rows if r[9] == 'OK' and r[11] == 'OK']
    print(f'{len(rows)} structures collected -> {out_path}')
    if ok:
        d = np.array([r[8] - r[10] for r in ok])
        print(f'{len(ok)} with OK gaps in both: mean(opt-noopt)={d.mean():+.4f} Eh, '
              f'MAE={np.abs(d).mean():.4f} Eh')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sample-path', default='./results/samples/charge-gap-max0.05.pt')
    ap.add_argument('--workdir', default='./orca-runs-rerun/gap-opt/')
    ap.add_argument('--index-file', default='./results/gap-final/values.txt',
                    help='values.txt from the unoptimised run; column 2 = dataset index')
    ap.add_argument('--indices', type=int, nargs='*',
                    help='explicit dataset indices (overrides --index-file)')
    ap.add_argument('--n-cpu', type=int, default=16)
    ap.add_argument('--nchunks', type=int, default=1)
    ap.add_argument('--chunk', type=int, default=0)
    ap.add_argument('--opt-level', default='normal',
                    help='xtb --opt level (crude|sloppy|loose|normal|tight|vtight)')
    ap.add_argument('--skip-noconv', action='store_true',
                    help='skip the DFT single point when xtb did not converge')
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--collect', action='store_true',
                    help='only merge gaps/*.txt into <workdir>/values.txt')
    args = ap.parse_args()

    workdir = os.path.abspath(args.workdir)
    os.makedirs(os.path.join(workdir, 'gaps'), exist_ok=True)
    if args.collect:
        collect(workdir, args.index_file, os.path.join(workdir, 'values.txt'))
        return

    import torch
    from run_orca import ORCARunner

    if args.indices:
        ds_list = list(args.indices)
    else:
        ds_list = sorted({int(l.split()[1]) for l in open(args.index_file)
                          if l.strip() and not l.startswith('#')})
    samples = torch.load(args.sample_path, map_location='cpu')
    # Spread big and small structures evenly over array tasks.
    ds_list.sort(key=lambda ds: samples[ds].atom_num.numel())
    mine = [ds for k, ds in enumerate(ds_list) if k % args.nchunks == args.chunk]
    if not args.overwrite:
        mine = [ds for ds in mine
                if not os.path.exists(os.path.join(workdir, 'gaps', f'{ds}.txt'))]
    print(f'[chunk {args.chunk}/{args.nchunks}] {len(mine)} structures: {mine}', flush=True)

    runner = ORCARunner(nprocs=args.n_cpu, workdir=workdir)
    for ds in mine:
        run_one(samples[ds], ds, workdir, runner, args)


if __name__ == '__main__':
    main()
