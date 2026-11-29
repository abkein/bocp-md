"""End-to-end regression checks; artifacts live in the explicit CMake build tree."""

import argparse
import csv
import math
import subprocess
from pathlib import Path

SIMULATION_FIELDS = [
    "phase",
    "step",
    "phase_step",
    "time",
    "temperature",
    "kinetic_per_ion",
    "pair_per_ion",
    "background_per_ion",
    "background_self_per_ion",
    "electrostatic_per_ion",
    "total_per_ion",
    "elapsed_seconds",
    "force_seconds",
]
BENCHMARK_FIELDS = ["evaluation", "seconds", "distinct_pairs", "pairs_per_second"]


def read_csv(path, expected_fields):
    with path.open() as source:
        reader = csv.DictReader(line for line in source if not line.startswith("#"))
        if reader.fieldnames != expected_fields:
            raise AssertionError(
                f"{path}: invalid CSV header: expected {expected_fields!r}, "
                f"got {reader.fieldnames!r}. Check for a blank line before the header."
            )
        rows = list(reader)
    for index, row in enumerate(rows, start=1):
        if None in row or any(value is None for value in row.values()):
            raise AssertionError(f"{path}: CSV record {index} has the wrong number of fields: {row!r}")
    return rows


def read_metadata(path):
    return dict(
        line[2:].rstrip().split("=", 1)
        for line in path.read_text().splitlines()
        if line.startswith("# ") and "=" in line
    )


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
            raise AssertionError(f"Unexpected exit {result.returncode}: {command}\n{result.stdout}\n{result.stderr}")
        return result

    assert "--particles" in invoke(["--help"], ranks=2).stdout
    base = [
        "--particles",
        "521",
        "--gamma",
        "2",
        "--dt",
        "0.0002",
        "--equil-steps",
        "5",
        "--steps",
        "9",
        "--sample-every",
        "4",
        "--seed",
        "13",
    ]
    reference = None
    pressure_reference = None
    for ranks, threads in [(1, 1), (2, 2), (3, 1)]:
        output = args.work_dir / f"parallel-{ranks}-{threads}.csv"
        invoke(
            [*base, "--threads", str(threads), "--pressure-spheres", "3", "--output", str(output), "--overwrite"], ranks
        )
        rows = read_csv(output, SIMULATION_FIELDS)
        metadata = read_metadata(output)
        assert int(metadata["pressure_spheres"]) == 3
        assert [float(v) for v in metadata["pressure_radii_over_R"].split(",")] == [1.0, 2 / 3, 1 / 3]
        pressure_path = output.with_name(output.stem + "-pressure.csv")
        assert Path(metadata["pressure_output"]) == pressure_path
        pressure_rows = read_csv(pressure_path, ["step", "p0", "p1", "p2"])
        production_rows = [row for row in rows if row["phase"] == "production"]
        assert metadata["pressure_phase"] == "production"
        assert [int(row["step"]) for row in pressure_rows] == [5, 9, 13, 14]
        assert len(pressure_rows) == len(production_rows)
        for row, pressure in zip(production_rows, pressure_rows, strict=True):
            assert row["step"] == pressure["step"]
            energy_pressure = (
                2 * float(row["kinetic_per_ion"])
                + float(row["pair_per_ion"])
                - 2 * float(row["background_per_ion"])
                - 5 * float(row["background_self_per_ion"])
            ) / (4 * math.pi)
            assert math.isclose(float(pressure["p0"]), energy_pressure, rel_tol=3e-11, abs_tol=3e-11)
            assert all(math.isfinite(float(value)) for value in pressure.values())
        if pressure_reference is not None:
            for expected, row in zip(pressure_reference, pressure_rows, strict=True):
                for column in row:
                    assert math.isclose(float(row[column]), float(expected[column]), rel_tol=3e-11, abs_tol=3e-11), (
                        column
                    )
        pressure_reference = pressure_rows
        assert [(row["phase"], int(row["phase_step"])) for row in rows] == [
            ("equilibration", 0),
            ("equilibration", 4),
            ("equilibration", 5),
            ("production", 0),
            ("production", 4),
            ("production", 8),
            ("production", 9),
        ]
        for row in rows:
            for column, value in row.items():
                if column != "phase":
                    assert math.isfinite(float(value)), (column, value)
            n = 521
            assert math.isclose(float(row["background_self_per_ion"]), 0.6 * n ** (2 / 3), rel_tol=1e-14)
            assert math.isclose(float(row["temperature"]), 2 * float(row["kinetic_per_ion"]) / 3, rel_tol=1e-14)
            total = sum(
                float(row[k])
                for k in ["pair_per_ion", "background_per_ion", "background_self_per_ion", "kinetic_per_ion"]
            )
            assert math.isclose(float(row["total_per_ion"]), total, abs_tol=1e-13)
        # The phase switch itself changes neither position nor velocity.
        for field in rows[2]:
            if field not in {"phase", "phase_step", "elapsed_seconds", "force_seconds"}:
                assert math.isclose(float(rows[2][field]), float(rows[3][field]), rel_tol=3e-11, abs_tol=3e-11), field
        if reference is None:
            reference = rows
        else:
            for expected, actual in zip(reference, rows, strict=True):
                for field in expected:
                    if field in {"phase", "elapsed_seconds", "force_seconds"}:
                        continue
                    assert math.isclose(float(expected[field]), float(actual[field]), rel_tol=3e-11, abs_tol=3e-11), (
                        field,
                        expected[field],
                        actual[field],
                    )

    # Reproduce the original extra-newline failure and require an actionable
    # diagnostic instead of a downstream KeyError for "phase".
    malformed = args.work_dir / "blank-header.csv"
    malformed.write_text(output.read_text().replace("\nphase,", "\n\nphase,", 1))
    try:
        read_csv(malformed, SIMULATION_FIELDS)
    except AssertionError as error:
        assert str(malformed) in str(error) and "invalid CSV header" in str(error), str(error)
    else:
        raise AssertionError("A blank CSV header was accepted")

    fresh = args.work_dir / "exclusive-create.csv"
    fresh.unlink(missing_ok=True)
    fresh.with_name(fresh.stem + "-pressure.csv").unlink(missing_ok=True)
    invoke([*base, "--output", str(fresh)], ranks=2)
    assert read_csv(fresh, SIMULATION_FIELDS)

    protected = args.work_dir / "protected.csv"
    protected.write_text("preserve this file\n")
    failure = invoke([*base, "--output", str(protected)], ranks=2, success=False)
    assert "Cannot create" in failure.stderr and str(protected) in failure.stderr, failure.stderr
    assert protected.read_text() == "preserve this file\n"
    invoke([*base, "--output", str(protected), "--overwrite"], ranks=2)
    assert read_csv(protected, SIMULATION_FIELDS)

    # Linux's full device opens successfully but rejects writes/flushes. A disk
    # error must abort the MPI run rather than silently reporting success.
    if Path("/dev/full").exists():
        failure = invoke(
            [*base, "--pressure-spheres", "0", "--output", "/dev/full", "--overwrite"], ranks=2, success=False
        )
        assert "Failed to write /dev/full" in failure.stderr, failure.stderr

    # Existing pressure output must be detected before creating the main file.
    custom_main = args.work_dir / "custom-main.csv"
    custom_main.unlink(missing_ok=True)
    custom_pressure = args.work_dir / "custom-pressure.csv"
    custom_pressure.write_text("preserve pressure\n")
    failure = invoke(
        [*base, "--output", str(custom_main), "--pressure-output", str(custom_pressure)], ranks=2, success=False
    )
    assert str(custom_pressure) in failure.stderr and not custom_main.exists()
    assert custom_pressure.read_text() == "preserve pressure\n"
    invoke([*base, "--output", str(custom_main), "--pressure-output", str(custom_pressure), "--overwrite"], ranks=2)
    assert read_csv(custom_pressure, ["step", "p0"])
    invoke([*base, "--output", str(custom_main), "--pressure-output", str(custom_main), "--overwrite"], success=False)
    disabled = args.work_dir / "pressure-disabled.csv"
    disabled_pressure = disabled.with_name(disabled.stem + "-pressure.csv")
    disabled_pressure.unlink(missing_ok=True)
    invoke([*base, "--pressure-spheres", "0", "--output", str(disabled), "--overwrite"])
    assert not disabled_pressure.exists() and read_metadata(disabled)["pressure_spheres"] == "0"

    invalid = [
        [],
        ["--particles", "0", "--benchmark"],
        ["--particles", "-1", "--benchmark"],
        ["--particles", "2", "--gamma", "nan"],
        [*base, "--threads", "0"],
        [*base, "--friction", "-1"],
        [*base, "--particles", "5"],
        [*base, "--typo"],
        [*base, "--benchmark-repeats", "3"],
        [*base, "--output"],
        [*base, "--pressure-spheres", "-1"],
        [*base, "--pressure-spheres", "2147483648"],
        [*base, "--pressure-spheres", "0", "--pressure-output", "ignored.csv"],
        ["--particles", "2", "--benchmark", "--pressure-spheres", "2"],
    ]
    for options in invalid:
        invoke(options, ranks=2, success=False)

    for options in [
        ["--init", "fcc"],
        ["--min-distance", "-0.1"],
        ["--max-tries", "0"],
        ["--bcc-dx", "0.2"],
        ["--init", "bcc", "--bcc-dx", "1"],
        ["--init", "bcc", "--bcc-dy", "-0.1"],
        ["--init", "bcc", "--min-distance", "0.1"],
    ]:
        invoke([*base, *options], ranks=2, success=False)

    failure = invoke(
        [
            "--particles",
            "2",
            "--benchmark",
            "--min-distance",
            "10",
            "--max-tries",
            "3",
            "--output",
            str(args.work_dir / "impossible.csv"),
            "--overwrite",
        ],
        ranks=2,
        success=False,
    )
    assert "ion 2 of 2" in failure.stderr and "MAXTRY=3" in failure.stderr, failure.stderr

    # The re-cut BCC count must reach every rank, and all output normalizations
    # must use that actual count. Verify both an undisplaced and displaced cut.
    for offsets in [[], ["--bcc-dx", "0.125", "--bcc-dy", "0.25", "--bcc-dz", "0.375"]]:
        reference = None
        for ranks in [1, 3]:
            output = args.work_dir / f"bcc-{bool(offsets)}-r{ranks}.csv"
            invoke(
                [
                    "--particles",
                    "1000",
                    "--gamma",
                    "2",
                    "--dt",
                    "0.0002",
                    "--equil-steps",
                    "2",
                    "--steps",
                    "3",
                    "--sample-every",
                    "1",
                    "--init",
                    "bcc",
                    *offsets,
                    "--threads",
                    "2",
                    "--output",
                    str(output),
                    "--overwrite",
                ],
                ranks,
            )
            metadata = read_metadata(output)
            actual = int(metadata["particles"])
            assert int(metadata["requested_particles"]) == 1000
            assert metadata["initialization"] == "bcc" and int(metadata["bcc_iterations"]) > 0
            assert math.isclose(float(metadata["radius"]), actual ** (1 / 3), rel_tol=1e-14)
            if not offsets:
                assert actual != 1000 and int(metadata["bcc_iterations"]) > 1
            rows = read_csv(output, SIMULATION_FIELDS)
            pressure_rows = read_csv(Path(metadata["pressure_output"]), ["step", "p0"])
            production_rows = [row for row in rows if row["phase"] == "production"]
            assert [int(row["step"]) for row in pressure_rows] == [2, 3, 4, 5]
            assert len(pressure_rows) == len(production_rows)
            for row, pressure in zip(production_rows, pressure_rows, strict=True):
                energy_pressure = (
                    2 * float(row["kinetic_per_ion"])
                    + float(row["pair_per_ion"])
                    - 2 * float(row["background_per_ion"])
                    - 5 * float(row["background_self_per_ion"])
                ) / (4 * math.pi)
                assert math.isclose(float(pressure["p0"]), energy_pressure, rel_tol=3e-11, abs_tol=3e-11)
            for row in rows:
                assert math.isclose(float(row["background_self_per_ion"]), 0.6 * actual ** (2 / 3), rel_tol=1e-14)
            if reference is not None:
                assert reference[0] == actual
                for expected, row in zip(reference[1], rows, strict=True):
                    for field in SIMULATION_FIELDS:
                        if field not in {"phase", "elapsed_seconds", "force_seconds"}:
                            assert math.isclose(
                                float(expected[field]), float(row[field]), rel_tol=3e-11, abs_tol=3e-11
                            ), field
            reference = actual, rows

    # NVE starts without a thermostat, and endpoints are written even for long sampling intervals.
    output = args.work_dir / "nve.csv"
    invoke(
        [
            "--particles",
            "1",
            "--gamma",
            "10",
            "--dt",
            "0.001",
            "--equil-steps",
            "0",
            "--steps",
            "200",
            "--sample-every",
            "1000",
            "--output",
            str(output),
            "--overwrite",
        ]
    )
    rows = read_csv(output, SIMULATION_FIELDS)
    assert len(rows) == 2 and all(row["phase"] == "production" for row in rows)
    pressure_rows = read_csv(Path(read_metadata(output)["pressure_output"]), ["step", "p0"])
    assert [int(row["step"]) for row in pressure_rows] == [0, 200]
    assert abs(float(rows[-1]["total_per_ion"]) - float(rows[0]["total_per_ion"])) < 1e-6

    output = args.work_dir / "benchmark.csv"
    invoke(
        ["--particles", "257", "--benchmark", "--benchmark-repeats", "2", "--output", str(output), "--overwrite"],
        ranks=2,
    )
    rows = read_csv(output, BENCHMARK_FIELDS)
    assert len(rows) == 2
    for row in rows:
        assert float(row["seconds"]) > 0
        assert float(row["distinct_pairs"]) == 257 * 256 / 2
        assert float(row["pairs_per_second"]) > 0
    print("CLI, output, and MPI/thread agreement tests passed")


if __name__ == "__main__":
    main()
