"""End-to-end regression checks; artifacts live in the explicit CMake build tree."""

import argparse
import csv
import json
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
    "pressure",
    "elapsed_seconds",
]
BENCHMARK_FIELDS = ["evaluation", "seconds", "distinct_pairs", "pairs_per_second"]


def read_csv(path, expected_fields):
    with path.open() as source:
        reader = csv.DictReader(source)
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
    metadata = json.loads(path.with_suffix(".json").read_text())
    assert isinstance(metadata, dict)
    for field in ["fast_math", "check_mpi_hot", "benchmark"]:
        assert type(metadata[field]) is bool, (field, metadata[field])
    for field in ["particles", "requested_particles", "seed", "mpi_ranks", "omp_threads_per_rank", "pressure_spheres"]:
        assert type(metadata[field]) is int, (field, metadata[field])
    assert isinstance(metadata["pressure_radii_over_R"], list)
    assert math.isfinite(metadata["elapsed_seconds"]) and metadata["elapsed_seconds"] > 0
    return metadata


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
        assert metadata["pressure_spheres"] == 3
        assert metadata["pressure_radii_over_R"] == [1.0, 2 / 3, 1 / 3]
        assert metadata["mpi_ranks"] == ranks and metadata["omp_threads_per_rank"] == threads
        assert metadata["seed"] == 13 and metadata["benchmark"] is False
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
            assert float(row["pressure"]) <= energy_pressure + 3e-11
            if int(row["phase_step"]) == 0:
                assert math.isclose(float(row["pressure"]), energy_pressure, rel_tol=3e-11, abs_tol=3e-11)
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
            if field not in {"phase", "phase_step", "elapsed_seconds", "pressure"}:
                assert math.isclose(float(rows[2][field]), float(rows[3][field]), rel_tol=3e-11, abs_tol=3e-11), field
        if reference is None:
            reference = rows
        else:
            for expected, actual in zip(reference, rows, strict=True):
                for field in expected:
                    if field in {"phase", "elapsed_seconds"}:
                        continue
                    assert math.isclose(float(expected[field]), float(actual[field]), rel_tol=3e-11, abs_tol=3e-11), (
                        field,
                        expected[field],
                        actual[field],
                    )

    # Reproduce the original extra-newline failure and require an actionable
    # diagnostic instead of a downstream KeyError for "phase".
    malformed = args.work_dir / "blank-header.csv"
    malformed.write_text("\n" + output.read_text())
    try:
        read_csv(malformed, SIMULATION_FIELDS)
    except AssertionError as error:
        assert str(malformed) in str(error) and "invalid CSV header" in str(error), str(error)
    else:
        raise AssertionError("A blank CSV header was accepted")

    fresh = args.work_dir / "exclusive-create.csv"
    fresh.unlink(missing_ok=True)
    fresh.with_suffix(".json").unlink(missing_ok=True)
    fresh_pressure = fresh.with_name(fresh.stem + "-pressure.csv")
    fresh_pressure.unlink(missing_ok=True)
    invoke([*base, "--output", str(fresh)], ranks=2)
    assert read_csv(fresh, SIMULATION_FIELDS)
    metadata = read_metadata(fresh)
    assert metadata["particles"] == 521 and metadata["pressure_spheres"] == 0
    assert metadata["pressure_radii_over_R"] == [] and metadata["pressure_output"] == ""
    assert not fresh_pressure.exists()

    protected = args.work_dir / "protected.csv"
    protected.write_text("preserve this file\n")
    failure = invoke([*base, "--output", str(protected)], ranks=2, success=False)
    assert "Cannot create" in failure.stderr and str(protected) in failure.stderr, failure.stderr
    assert protected.read_text() == "preserve this file\n"
    invoke([*base, "--output", str(protected), "--overwrite"], ranks=2)
    assert read_csv(protected, SIMULATION_FIELDS)

    # Linux's full device opens successfully but rejects writes/flushes. Keep
    # its companion output in the test directory by using a symlink.
    if Path("/dev/full").exists():
        for suffix in [".csv", ".json"]:
            full = args.work_dir / f"full-{suffix[1:]}.csv"
            full.unlink(missing_ok=True)
            full.with_suffix(".json").unlink(missing_ok=True)
            full.with_suffix(suffix).symlink_to("/dev/full")
            failure = invoke(
                [*base, "--pressure-spheres", "0", "--output", str(full), "--overwrite"], ranks=2, success=False
            )
            assert f"Failed to write {full.with_suffix(suffix)}" in failure.stderr, failure.stderr
            if suffix == ".csv":
                # Metadata is already available even if the run fails later.
                incomplete_metadata = json.loads(full.with_suffix(".json").read_text())
                assert incomplete_metadata["particles"] == 521 and "elapsed_seconds" not in incomplete_metadata

    # Existing metadata must be detected before creating either CSV file.
    one_sphere = [*base, "--pressure-spheres", "1"]
    protected_main = args.work_dir / "protected-metadata.csv"
    protected_main.unlink(missing_ok=True)
    protected_pressure = protected_main.with_name(protected_main.stem + "-pressure.csv")
    protected_pressure.unlink(missing_ok=True)
    protected_metadata = protected_main.with_suffix(".json")
    protected_metadata.write_text("preserve metadata\n")
    failure = invoke([*one_sphere, "--output", str(protected_main)], ranks=2, success=False)
    assert str(protected_metadata) in failure.stderr and not protected_main.exists() and not protected_pressure.exists()
    assert protected_metadata.read_text() == "preserve metadata\n"
    invoke([*one_sphere, "--output", str(protected_main), "--overwrite"], ranks=2)
    assert read_metadata(protected_main)["particles"] == 521

    # Existing pressure output must be detected before creating the main file.
    custom_main = args.work_dir / "custom-main.csv"
    custom_main.unlink(missing_ok=True)
    custom_main.with_suffix(".json").unlink(missing_ok=True)
    custom_pressure = args.work_dir / 'custom-"pressure\\data.csv'
    custom_pressure.write_text("preserve pressure\n")
    failure = invoke(
        [*one_sphere, "--output", str(custom_main), "--pressure-output", str(custom_pressure)], ranks=2, success=False
    )
    assert (
        str(custom_pressure) in failure.stderr
        and not custom_main.exists()
        and not custom_main.with_suffix(".json").exists()
    )
    assert custom_pressure.read_text() == "preserve pressure\n"
    invoke(
        [*one_sphere, "--output", str(custom_main), "--pressure-output", str(custom_pressure), "--overwrite"], ranks=2
    )
    assert read_csv(custom_pressure, ["step", "p0"])
    assert read_metadata(custom_main)["pressure_output"] == str(custom_pressure)
    invoke(
        [*one_sphere, "--output", str(custom_main), "--pressure-output", str(custom_main), "--overwrite"], success=False
    )
    previous = custom_main.with_suffix(".json").read_text()
    for options in [
        ["--output", str(custom_main.with_suffix(".json"))],
        ["--output", str(custom_main), "--pressure-output", str(custom_main.with_suffix(".json"))],
    ]:
        failure = invoke([*one_sphere, *options, "--overwrite"], ranks=2, success=False)
        assert "must be different files" in failure.stderr, failure.stderr
        assert custom_main.with_suffix(".json").read_text() == previous

    # Symlink and hard-link aliases must not let one output truncate another.
    for hard_link in [False, True]:
        alias = args.work_dir / f"alias-{hard_link}.csv"
        alias.unlink(missing_ok=True)
        if hard_link:
            alias.hardlink_to(custom_main.with_suffix(".json"))
        else:
            alias.symlink_to(custom_main.with_suffix(".json"))
        failure = invoke(
            [*one_sphere, "--output", str(custom_main), "--pressure-output", str(alias), "--overwrite"],
            ranks=2,
            success=False,
        )
        assert "must be different files" in failure.stderr, failure.stderr
        assert custom_main.with_suffix(".json").read_text() == previous
    disabled = args.work_dir / "pressure-disabled.csv"
    disabled_pressure = disabled.with_name(disabled.stem + "-pressure.csv")
    disabled_pressure.unlink(missing_ok=True)
    invoke([*base, "--pressure-spheres", "0", "--output", str(disabled), "--overwrite"])
    disabled_metadata = read_metadata(disabled)
    assert not disabled_pressure.exists() and disabled_metadata["pressure_spheres"] == 0
    assert disabled_metadata["pressure_radii_over_R"] == [] and disabled_metadata["pressure_output"] == ""

    no_extension = args.work_dir / "without-extension"
    invoke([*base, "--output", str(no_extension), "--overwrite"])
    assert read_metadata(no_extension)["particles"] == 521 and read_csv(no_extension, SIMULATION_FIELDS)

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
        [*base, "--pressure-output", "ignored.csv"],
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
                    "--pressure-spheres",
                    "1",
                    "--threads",
                    "2",
                    "--output",
                    str(output),
                    "--overwrite",
                ],
                ranks,
            )
            metadata = read_metadata(output)
            actual = metadata["particles"]
            assert metadata["requested_particles"] == 1000
            assert metadata["initialization"] == "bcc" and metadata["bcc_iterations"] > 0
            assert math.isclose(metadata["radius"], actual ** (1 / 3), rel_tol=1e-14)
            if not offsets:
                assert actual != 1000 and metadata["bcc_iterations"] > 1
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
                        if field not in {"phase", "elapsed_seconds"}:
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
            "--seed",
            str(2**64 - 1),
            "--pressure-spheres",
            "1",
            "--output",
            str(output),
            "--overwrite",
        ]
    )
    rows = read_csv(output, SIMULATION_FIELDS)
    assert len(rows) == 2 and all(row["phase"] == "production" for row in rows)
    assert read_metadata(output)["seed"] == 2**64 - 1
    pressure_rows = read_csv(Path(read_metadata(output)["pressure_output"]), ["step", "p0"])
    assert [int(row["step"]) for row in pressure_rows] == [0, 200]
    assert abs(float(rows[-1]["total_per_ion"]) - float(rows[0]["total_per_ion"])) < 1e-6

    # One BCC ion starts at the origin. Its motion stays on a diameter, so we
    # can reproduce every impulse with a scalar Verlet step and explicit hits.
    output = args.work_dir / "wall-virial.csv"
    dt = 0.25
    invoke(
        [
            "--particles",
            "1",
            "--init",
            "bcc",
            "--gamma",
            "0.001",
            "--friction",
            "0",
            "--dt",
            str(dt),
            "--equil-steps",
            "5",
            "--steps",
            "7",
            "--sample-every",
            "3",
            "--output",
            str(output),
            "--overwrite",
        ],
        ranks=2,
    )
    rows = read_csv(output, SIMULATION_FIELDS)
    position = 0.0
    velocity = math.sqrt(2 * float(rows[0]["kinetic_per_ion"]))
    previous_step = 0
    multiple_hits = False
    for row in rows:
        step = int(row["step"])
        impulse = 0.0
        for _ in range(step - previous_step):
            velocity -= position * dt / 2
            position += velocity * dt
            hits = 0
            while abs(position) > 1:
                position = math.copysign(2.0, position) - position
                impulse += 2 * abs(velocity)
                velocity = -velocity
                hits += 1
            multiple_hits |= hits > 1
            velocity -= position * dt / 2
        duration = (step - previous_step) * dt
        wall_virial = -impulse / duration if duration else 0.0
        expected = (velocity**2 - position**2 + wall_virial) / (4 * math.pi)
        assert math.isclose(float(row["pressure"]), expected, rel_tol=1e-11, abs_tol=1e-11), (row, expected)
        previous_step = step
    assert multiple_hits

    output = args.work_dir / "benchmark.csv"
    invoke(
        ["--particles", "257", "--benchmark", "--benchmark-repeats", "2", "--output", str(output), "--overwrite"],
        ranks=2,
    )
    rows = read_csv(output, BENCHMARK_FIELDS)
    assert len(rows) == 2
    metadata = read_metadata(output)
    assert metadata["benchmark"] is True and metadata["particles"] == 257
    assert metadata["pressure_spheres"] == 0 and metadata["pressure_radii_over_R"] == []
    for row in rows:
        assert float(row["seconds"]) > 0
        assert float(row["distinct_pairs"]) == 257 * 256 / 2
        assert float(row["pairs_per_second"]) > 0
    print("CLI, output, and MPI/thread agreement tests passed")


if __name__ == "__main__":
    main()
