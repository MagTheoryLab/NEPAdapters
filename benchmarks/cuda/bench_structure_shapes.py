"""Compare two plugin directories on identical static LAMMPS full lists (one GPU)."""

import argparse
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import tempfile


def write_model(path, nr, na, br, ba, angular):
    dim = nr + 1 + (angular + 1) * (na + 1)
    ann = 2 * 80 * (dim + 2) + 1
    coeff = 4 * ((nr + 1) * (br + 1) + (na + 1) * (ba + 1))
    rng = random.Random(42)
    with path.open("w") as f:
        f.write(f"""nep4 2 C Si
cutoff 6 4 160 64
n_max {nr} {na}
basis_size {br} {ba}
l_max {angular} 2 0
ANN 80 0
""")
        for _ in range(ann + coeff):
            print(rng.uniform(-0.04, 0.04), file=f)
        f.write("1\n" * dim)


def prepare(directory):
    cases = []
    with (directory / "matrix.in").open("w") as stream:
        for shape in [(2, 2, 6, 6, 4), (4, 4, 8, 8, 4), (6, 6, 10, 10, 4), (8, 8, 12, 12, 4),
                      (9, 8, 13, 12, 4), (12, 8, 16, 12, 4), (4, 4, 8, 8, 5)]:
            name = "_".join(map(str, shape))
            write_model(directory / name, *shape)
            for nx in ((16, 17, 64) if shape[0] == 8 else (16, 17)):
                cases.append((name, nx * 32 * 32))
                stream.write(f"""clear
units metal
atom_style atomic
lattice sc 2.25
region box block 0 {nx} 0 32 0 32
create_box 2 box
create_atoms 1 box
set group all type/fraction 2 0.5 1729
mass * 12
neighbor 1 bin
neigh_modify every 1 delay 0 check yes
pair_style nep/gpu/kk
pair_coeff * * {name} C Si
thermo 100
run 20
run 100
""")
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lmp")
    parser.add_argument("plugins", nargs=2, type=Path)
    args = parser.parse_args()
    for directory in args.plugins:
        if not (directory / "nepadaptersgpuplugin.so").is_file():
            parser.error(f"missing nepadaptersgpuplugin.so in {directory}")
    with tempfile.TemporaryDirectory() as tmp:
        cases = prepare(Path(tmp))
        samples = {case: [[], []] for case in cases}
        for repeat in range(5):
            for i in (range(2) if repeat % 2 == 0 else (1, 0)):
                result = subprocess.run(
                    [args.lmp, "-k", "on", "g", "1", "-sf", "kk", "-pk", "kokkos",
                     "neigh", "full", "newton", "off", "-in", "matrix.in", "-log", "none"],
                    cwd=tmp, env=dict(os.environ, LAMMPS_PLUGIN_PATH=str(args.plugins[i].resolve())),
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                loops = re.findall(r"Loop time of (\S+) .* for 100 steps with (\d+) atoms", result.stdout)
                if result.returncode or [int(n) for _, n in loops] != [n for _, n in cases]:
                    raise RuntimeError(result.stdout[-2000:])
                for case, (seconds, _) in zip(cases, loops):
                    samples[case][i].append(float(seconds) * 10)
        print("nr_na_br_ba_L atoms base_ms MAD candidate_ms MAD speedup")
        for case, (a, b) in samples.items():
            ma, mb = statistics.median(a), statistics.median(b)
            da = statistics.median(abs(x - ma) for x in a)
            db = statistics.median(abs(x - mb) for x in b)
            print(*case, f"{ma:.5f} {da:.5f} {mb:.5f} {db:.5f} {ma/mb:.4f}")


if __name__ == "__main__":
    main()
