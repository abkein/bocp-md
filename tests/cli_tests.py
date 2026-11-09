"""End-to-end regression checks; artifacts live in the explicit CMake build tree."""

import argparse
import csv
import math
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True)
    parser.add_argument("--mpiexec", required=True)
    parser.add_argument("--numproc-flag", required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)

    def invoke(options, ranks=1, success=True):
        command = [args.mpiexec, args.numproc_flag, str(ranks), args.binary, *options]
        result = subprocess.run(command, text=True, capture_output=True, timeout=30)
        if (result.returncode == 0) != success:
            raise AssertionError(f"Unexpected exit {result.returncode}: {command}\n"
                                 f"{result.stdout}\n{result.stderr}")
        return result

    def read(path):
        with path.open() as source:
            return list(csv.DictReader(line for line in source if not line.startswith("#")))

    assert "--particles" in invoke(["--help"], ranks=2).stdout
    base = ["--particles", "521", "--gamma", "2", "--dt", "0.0002",
            "--equil-steps", "5", "--steps", "9", "--sample-every", "4", "--seed", "13"]
    reference = None
    for ranks, threads in [(1, 1), (2, 2), (3, 1)]:
        output = args.work_dir / f"parallel-{ranks}-{threads}.csv"
        invoke([*base, "--threads", str(threads), "--output", str(output), "--overwrite"], ranks)
        rows = read(output)
        assert [(row["phase"], int(row["phase_step"])) for row in rows] == [
            ("equilibration", 0), ("equilibration", 4), ("equilibration", 5),
            ("production", 0), ("production", 4), ("production", 8), ("production", 9)]
        for row in rows:
            for column, value in row.items():
                if column != "phase":
                    assert math.isfinite(float(value)), (column, value)
            n = 521
            assert math.isclose(float(row["background_self_per_ion"]), 0.6 * n**(2/3), rel_tol=1e-14)
            assert math.isclose(float(row["temperature"]), 2 * float(row["kinetic_per_ion"]) / 3, rel_tol=1e-14)
            total = sum(float(row[k]) for k in ["pair_per_ion", "background_per_ion",
                                                 "background_self_per_ion", "kinetic_per_ion"])
            assert math.isclose(float(row["total_per_ion"]), total, abs_tol=1e-13)
        # The phase switch itself changes neither position nor velocity.
        for field in rows[2]:
            if field not in {"phase", "phase_step", "elapsed_seconds"}:
                assert rows[2][field] == rows[3][field], field
        if reference is None:
            reference = rows
        else:
            for expected, actual in zip(reference, rows, strict=True):
                for field in expected:
                    if field in {"phase", "elapsed_seconds", "force_seconds"}:
                        continue
                    assert math.isclose(float(expected[field]), float(actual[field]), rel_tol=3e-11,
                                        abs_tol=3e-11), (field, expected[field], actual[field])

    protected = args.work_dir / "protected.csv"
    protected.write_text("preserve this file\n")
    invoke([*base, "--output", str(protected)], ranks=2, success=False)
    assert protected.read_text() == "preserve this file\n"

    invalid = [[], ["--particles", "0", "--benchmark"],
               ["--particles", "-1", "--benchmark"], ["--particles", "2", "--gamma", "nan"],
               [*base, "--threads", "0"], [*base, "--friction", "-1"],
               [*base, "--particles", "5"], [*base, "--typo"],
               [*base, "--benchmark-repeats", "3"], [*base, "--output"]]
    for options in invalid:
        invoke(options, ranks=2, success=False)

    # NVE starts without a thermostat, and endpoints are written even for long sampling intervals.
    output = args.work_dir / "nve.csv"
    invoke(["--particles", "1", "--gamma", "10", "--dt", "0.001", "--equil-steps", "0",
            "--steps", "200", "--sample-every", "1000", "--output", str(output), "--overwrite"])
    rows = read(output)
    assert len(rows) == 2 and all(row["phase"] == "production" for row in rows)
    assert abs(float(rows[-1]["total_per_ion"]) - float(rows[0]["total_per_ion"])) < 1e-6

    output = args.work_dir / "benchmark.csv"
    invoke(["--particles", "257", "--benchmark", "--benchmark-repeats", "2",
            "--output", str(output), "--overwrite"], ranks=2)
    rows = read(output)
    assert len(rows) == 2
    for row in rows:
        assert float(row["seconds"]) > 0
        assert float(row["distinct_pairs"]) == 257 * 256 / 2
        assert float(row["pairs_per_second"]) > 0
    print("CLI, output, and MPI/thread agreement tests passed")


if __name__ == "__main__":
    main()
