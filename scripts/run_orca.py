import os
from typing import Literal
import datetime
import subprocess
import time


class ORCARunner:
    def __init__(
        self,
        workdir: str = './orca-runs/',
        jobtype: Literal['SP', 'OPT'] = 'SP',
        functional: str = 'TPSSh',
        basis: str = 'def2-TZVP',
        dispersion: str = 'd4',
        converge_threshold: str='TightSCF',
        nprocs: int = 1,
        scf_maxiter: int = 500,
    ):
        os.makedirs(workdir, exist_ok=True)
        self.workdir = os.path.abspath(workdir)
        
        self.jobtype = jobtype
        self.functional = functional
        self.basis = basis
        self.dispersion = dispersion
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
            return gap_a, gap_b
        except Exception as e:
            print(f"Error: {e}")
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
            # 1. Method
            lot = f"{self.functional} {self.dispersion} {self.basis}"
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
        cmd = f"orca {inp_path} > {out_path} 2> {err_path}"
        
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
        print(msg)
        end_time = time.time()
        print(f"Time taken: {end_time - start_time} seconds")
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


if __name__ == "__main__":
    runner = ORCARunner()
    hl_gap, _ = runner.cal_hl_gap(
        xyz_path="/rds/general/user/gr123/home/DiffTMC/scripts/orca-test/TULRIC.xyz",
    )
    print(hl_gap)