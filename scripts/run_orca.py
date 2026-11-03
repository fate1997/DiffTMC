import argparse
import datetime
import os
import shutil
import subprocess
import time
from typing import Literal

import torch
from loguru import logger

from difftmc.data import TMC
from difftmc.exp.analysis.mol3d import TMCEvaluator
from difftmc.exp.analysis.ligand import extract_rdmols


class ORCARunner:
    def __init__(
        self,
        workdir: str = './orca-runs/',
        jobtype: Literal['SP', 'OPT'] = 'SP',          # tmQM: single point on GFN2-xTB geometries
        functional: str = 'TPSSh',                     # tmQM functional
        basis: str = 'def2-SVP',                       # tmQM basis (was def2-TZVP)
        dispersion: str = 'd3bj',                      # tmQM dispersion: D3 with BJ damping (was d4)
        grid: str = 'DefGrid3',                        # densest ORCA 6 preset ~ Gaussian ultrafine (99,590)
        converge_threshold: str = 'TightSCF',
        nprocs: int = 1,
        scf_maxiter: int = 500,
    ):
        os.makedirs(workdir, exist_ok=True)
        self.workdir = os.path.abspath(workdir)
        logger.add(os.path.join(self.workdir, 'orca.log'))
        logger.info(f"ORCA runner initialized with workdir: {self.workdir}")

        self.jobtype = jobtype
        self.functional = functional
        self.basis = basis
        self.dispersion = dispersion
        self.grid = grid
        self.converge_threshold = converge_threshold
        self.nprocs = nprocs
        self.scf_maxiter = scf_maxiter

    def cal_hl_gap(
        self,
        xyz_path: str,
        name: str | None = None,
        charge: int = 0,
        multiplicity: int = 1,
    ) -> tuple[float, float]:
        try:
            out_path = self.run(xyz_path, name, charge, multiplicity)
            gap_a, gap_b = self.get_hl_gap(out_path)
            logger.info(f"HL gap: {gap_a}, {gap_b}")
            return gap_a, gap_b
        except Exception as e:
            logger.error(f"{xyz_path} Error: {e}")
            return None, None

    def prepare_inp(
        self,
        name: str,
        xyz_path: str,
        charge: int = 0,
        multiplicity: int = 1,
    ) -> str:
        inp_path = os.path.join(self.workdir, name, "orca.in")
        with open(inp_path, 'w') as f:
            # 1. Method line: functional + dispersion + basis + grid + jobtype + SCF threshold
            lot = f"{self.functional} {self.dispersion} {self.basis} {self.grid}"
            method_line = f"! {lot} {self.jobtype} {self.converge_threshold}"
            f.write(f"{method_line}\n\n")
            # 2. SCF Block
            f.write(f"%scf\n  MaxIter {self.scf_maxiter}\nend\n\n")
            # 3. PAL Block
            f.write(f"%pal\n  nproc {self.nprocs}\nend\n\n")
            # 4. File name and geometry block
            f.write(f'%base "{name}"\n\n')
            f.write(f"* xyzfile {charge} {multiplicity} {xyz_path}\n")
        return inp_path

    def run(
        self,
        xyz_path: str,
        name: str | None = None,
        charge: int = 0,
        multiplicity: int = 1,
    ) -> str:
        start_time = time.time()
        if name is None:
            timestamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
            name = f"{os.path.basename(xyz_path).split('.')[0]}-{self.jobtype}-{timestamp}"
        job_dir = os.path.join(self.workdir, name)
        os.makedirs(job_dir, exist_ok=True)

        inp_path = self.prepare_inp(name, xyz_path, charge, multiplicity)
        out_path = os.path.join(job_dir, "orca.out")
        err_path = os.path.join(job_dir, "orca.err")
        # ORCA requires its FULL executable path for parallel (nproc > 1) runs;
        # a bare "orca" only works for serial jobs.
        orca_exe = shutil.which("orca") or "orca"
        cmd = f"{orca_exe} {inp_path} > {out_path} 2> {err_path}"

        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(self.nprocs)
        process = subprocess.run(
            cmd,
            shell=True,
            env=env,
            capture_output=True,
            text=True,
            cwd=job_dir,
        )
        result = subprocess.CompletedProcess(
            args=process.args,
            returncode=process.returncode,
            stdout=process.stdout,
            stderr=process.stderr,
        )

        if result.returncode == 0:
            msg = f"Successfully finished."
        else:
            msg = f"Command failed, check job log file for detailed information"
            with open(err_path, "a") as f:
                f.write("\nError termination of ORCA...\n")
                f.write(result.stderr)
        logger.info(msg)
        end_time = time.time()
        logger.info(f"Time taken: {end_time - start_time} seconds")
        return out_path

    def get_hl_gap(
        self,
        output_path: str,
    ) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
        key = "NO   OCC          E(Eh)            E(eV)"
        read = False
        udft = False
        readb = False
        key2 = "SPIN DOWN ORBITALS"
        with open(output_path, "r") as f:
            for n, line in enumerate(f):
                if "ORBITAL ENERGIES" in line:
                    oe_a_occ = []
                    oe_a_vir = []
                    oe_b_occ = []
                    oe_b_vir = []
                if read:
                    line = line.split()
                    if len(line) != 4:
                        read = False
                    else:
                        if float(line[1]) > 0.1:
                            oe_a_occ.append(float(line[-2]))
                        else:
                            oe_a_vir.append(float(line[-2]))
                if readb:
                    line = line.split()
                    if len(line) != 4:
                        readb = False
                        udft = False
                    else:
                        if float(line[1]) > 0.1:
                            oe_b_occ.append(float(line[-2]))
                        else:
                            oe_b_vir.append(float(line[-2]))
                if key in line:
                    if udft:
                        readb = True
                    else:
                        read = True
                if key2 in line:
                    udft = True
        homo_a = oe_a_occ[-1]
        lumo_a = oe_a_vir[0]
        if len(oe_b_occ) == 0:
            homo_b = homo_a
            lumo_b = lumo_a
        else:
            homo_b = oe_b_occ[-1]
            lumo_b = oe_b_vir[0]
        gap_a = lumo_a - homo_a
        gap_b = lumo_b - homo_b

        return gap_a, gap_b


def filter_sample(sample: TMC, name: str) -> bool:
    evaluator = TMCEvaluator()
    mol3d = sample.to_mol3d()
    if not evaluator.connectivity(mol3d):
        logger.info(f"Connectivity: {name} is not connected")
        return False
    if evaluator.unknown_shape(mol3d):
        logger.info(f"Unknown shape: {name} is unknown")
        return False
    if not evaluator.non_overlap(mol3d):
        logger.info(f"Non-overlap: {name} is overlap")
        return False
    if extract_rdmols([sample])[0] is None:
        logger.info(f"RDKit: {name} is not valid")
        return False
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sample-path', type=str, required=True)
    parser.add_argument('--n-cpu', type=int, default=1)
    parser.add_argument('--workdir', type=str, default='./orca-runs-rerun/')
    parser.add_argument('--from-index', type=int, default=0)
    # Spin handling:
    #   --force-singlet  -> multiplicity = 1 for every complex (strict tmQM consistency:
    #                       tmQM computed all properties for the closed-shell singlet state)
    #   default (omit)   -> multiplicity taken from the sample (physically more reasonable
    #                       for open-shell d-metal complexes, but diverges from tmQM labels)
    parser.add_argument('--force-singlet', action='store_true',
                        help='Force closed-shell singlet (multiplicity=1) to match tmQM exactly.')
    args = parser.parse_args()
    samples = torch.load(args.sample_path, map_location='cpu')
    # Build the runner once: ORCARunner.__init__ registers a loguru file sink,
    # so constructing it every iteration leaks sinks and multiplies every log
    # line by the iteration count.
    runner = ORCARunner(nprocs=args.n_cpu, workdir=args.workdir)
    for i, sample in enumerate(samples[args.from_index:]):
        sample: TMC
        if not filter_sample(sample, f"{i+args.from_index}"):
            continue

        xyz_dir = os.path.join(runner.workdir, f"xyz")
        os.makedirs(xyz_dir, exist_ok=True)
        xyz_path = os.path.join(xyz_dir, f"{i}.xyz")
        sample.write(xyz_path)
        # Charge is stored in the last label column (see scripts/sample.py:
        # `y[:, -1] = charge_value`); y[1] is a property column and is always 0.
        charge = int(round(sample.y.flatten()[-1].item()))

        # Electron count must match multiplicity parity: a singlet (mult=1)
        # needs an even electron count, otherwise ORCA aborts with
        # "multiplicity is odd and number of electrons is odd -> impossible".
        n_elec = int(sample.atom_num.sum().item()) - charge
        parity_mult = 1 if n_elec % 2 == 0 else 2
        if args.force_singlet and parity_mult == 1:
            # Closed-shell singlet only where it is physically possible.
            multiplicity = 1
        else:
            # Lowest-spin state consistent with parity: singlet for even,
            # doublet for odd electron counts.
            multiplicity = parity_mult

        hl_gap_a, hl_gap_b = runner.cal_hl_gap(
            xyz_path, charge=charge, multiplicity=multiplicity
        )
        if hl_gap_a is None or hl_gap_b is None:
            continue
        with open(os.path.join(runner.workdir, f"HOMO-LUMO-GAP.txt"), "a") as f:
            f.write(f"{i} {xyz_path} {hl_gap_a:.6f} {hl_gap_b:.6f}\n")


if __name__ == "__main__":
    main()