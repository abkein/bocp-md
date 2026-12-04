"""End-to-end regression checks; artifacts live in the explicit CMake build tree."""

import argparse
import csv
import json
import math
import shutil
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
    for field in ["particles", "requested_particles", "seed", "mpi_ranks", "omp_threads_per_rank", "dump_every"]:
        assert type(metadata[field]) is int, (field, metadata[field])
    assert isinstance(metadata["dump_output"], str)
    assert type(metadata["dump_equilibration"]) is bool
    assert math.isfinite(metadata["elapsed_seconds"]) and metadata["elapsed_seconds"] > 0
    return metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True)
    parser.add_argument("--analyzer", required=True)
    parser.add_argument("--trajectory-check", required=True)
    parser.add_argument("--mpiexec", required=True)
    parser.add_argument("--numproc-flag", required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)

    def invoke(options, ranks=1, success=True, binary=args.binary):
        command = [args.mpiexec, args.numproc_flag, str(ranks), binary, *options]
        result = subprocess.run(command, text=True, capture_output=True, timeout=30)
        if (result.returncode == 0) != success:
            raise AssertionError(f"Unexpected exit {result.returncode}: {command}\n{result.stdout}\n{result.stderr}")
        return result

    def analyze(output, *options, ranks=1, success=True):
        return invoke([str(output.with_suffix(".bp")), *options], ranks, success, binary=args.analyzer)

    def pressure_csv(output):
        return output.with_name(output.stem + "-pressure.csv")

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
        invoke([*base, "--threads", str(threads), "--dump-every", "4", "--output", str(output), "--overwrite"], ranks)
        rows = read_csv(output, SIMULATION_FIELDS)
        metadata = read_metadata(output)
        assert metadata["dump_every"] == 4 and Path(metadata["dump_output"]) == output.with_suffix(".bp")
        analyze(output, "--pressure-spheres", "3", "--overwrite", ranks=ranks)
        assert metadata["mpi_ranks"] == ranks and metadata["omp_threads_per_rank"] == threads
        assert metadata["seed"] == 13 and metadata["benchmark"] is False
        pressure_path = output.with_name(output.stem + "-pressure.csv")
        pressure_rows = read_csv(pressure_path, ["step", "p0", "p1", "p2"])
        production_rows = [row for row in rows if row["phase"] == "production"]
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
    assert metadata["particles"] == 521 and metadata["dump_every"] == 0
    assert metadata["dump_output"] == "" and not fresh.with_suffix(".bp").exists()
    for with_dump, without in zip(reference, read_csv(fresh, SIMULATION_FIELDS), strict=True):
        for field in SIMULATION_FIELDS:
            if field not in {"elapsed_seconds", "phase"}:
                assert math.isclose(float(with_dump[field]), float(without[field]), abs_tol=3e-11, rel_tol=3e-11)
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
            failure = invoke([*base, "--output", str(full), "--overwrite"], ranks=2, success=False)
            assert f"Failed to write {full.with_suffix(suffix)}" in failure.stderr, failure.stderr
            if suffix == ".csv":
                # Metadata is already available even if the run fails later.
                incomplete_metadata = json.loads(full.with_suffix(".json").read_text())
                assert incomplete_metadata["particles"] == 521 and "elapsed_seconds" not in incomplete_metadata

    with_trajectory = [*base, "--dump-every", "3"]
    protected_main = args.work_dir / "protected-metadata.csv"
    protected_main.unlink(missing_ok=True)
    protected_metadata = protected_main.with_suffix(".json")
    protected_metadata.write_text("preserve metadata\n")
    failure = invoke([*with_trajectory, "--output", str(protected_main)], ranks=2, success=False)
    assert str(protected_metadata) in failure.stderr and not protected_main.exists()
    assert protected_metadata.read_text() == "preserve metadata\n"

    # Preflight the BP directory, even when it aliases another output.
    custom_main = args.work_dir / "custom-main.csv"
    custom_main.unlink(missing_ok=True)
    custom_main.with_suffix(".json").unlink(missing_ok=True)
    custom_bp = args.work_dir / 'custom-"frames.bp'
    if custom_bp.is_dir():
        shutil.rmtree(custom_bp)
    custom_bp.mkdir()
    options = [*with_trajectory, "--output", str(custom_main), "--dump-output", str(custom_bp)]
    for flags in [[], ["--overwrite"]]:
        failure = invoke([*options, *flags], ranks=2, success=False)
        assert (
            str(custom_bp) in failure.stderr
            and not custom_main.exists()
            and not custom_main.with_suffix(".json").exists()
        )
    custom_bp.rmdir()
    invoke([*options, "--overwrite"], ranks=2)
    assert read_metadata(custom_main)["dump_output"] == str(custom_bp)
    failure = invoke([*options], ranks=2, success=False)
    for alias in [custom_main, custom_main.with_suffix(".json"), custom_main.parent]:
        failure = invoke(
            [*with_trajectory, "--output", str(custom_main), "--dump-output", str(alias), "--overwrite"], success=False
        )
        assert "must be different files" in failure.stderr
    previous = custom_main.with_suffix(".json").read_bytes()
    for hard_link in [False, True]:
        alias = args.work_dir / f"alias-{hard_link}.bp"
        alias.unlink(missing_ok=True)
        if hard_link:
            alias.hardlink_to(custom_main.with_suffix(".json"))
        else:
            alias.symlink_to(custom_main.with_suffix(".json"))
        failure = invoke(
            [*with_trajectory, "--output", str(custom_main), "--dump-output", str(alias), "--overwrite"], success=False
        )
        assert "must be different files" in failure.stderr and custom_main.with_suffix(".json").read_bytes() == previous

    failure = invoke([*base, "--pressure-spheres", "3"], success=False)
    assert "bocp-analyze" in failure.stderr and "--dump-every" in failure.stderr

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
        [*base, "--dump-every", "0"],
        [*base, "--dump-every", "-1"],
        [*base, "--dump-output", "ignored.bp"],
        [*base, "--dump-equilibration"],
        ["--particles", "2", "--benchmark", "--dump-every", "2"],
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
                    "--dump-every",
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
            analyze(output, "--pressure-spheres", "1", "--overwrite", ranks=ranks)
            pressure_rows = read_csv(pressure_csv(output), ["step", "p0"])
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
            "--dump-every",
            "1000",
            "--output",
            str(output),
            "--overwrite",
        ]
    )
    rows = read_csv(output, SIMULATION_FIELDS)
    assert len(rows) == 2 and all(row["phase"] == "production" for row in rows)
    assert read_metadata(output)["seed"] == 2**64 - 1
    analyze(output, "--pressure-spheres", "1", "--overwrite", ranks=3)
    pressure_rows = read_csv(pressure_csv(output), ["step", "p0"])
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

    # Round-trip all fields and compare saved impulses to the main CSV. The
    # CSV and trajectory cadences differ, but both end on the same short interval.
    output = args.work_dir / "roundtrip.csv"
    invoke(
        [
            "--particles",
            "8",
            "--gamma",
            "0.1",
            "--seed",
            "13",
            "--dt",
            "0.125",
            "--equil-steps",
            "5",
            "--steps",
            "7",
            "--sample-every",
            "3",
            "--dump-every",
            "2",
            "--dump-equilibration",
            "--threads",
            "1",
            "--output",
            str(output),
            "--overwrite",
        ]
    )
    verified = invoke(["verify", str(output.with_suffix(".bp"))], binary=args.trajectory_check)
    saved = {int(row["step"]): row for row in csv.DictReader(verified.stdout.splitlines())}
    assert list(saved) == [0, 2, 4, 5, 7, 9, 11, 12]
    main_rows = read_csv(output, SIMULATION_FIELDS)
    previous = None
    wall_checks = 0
    for row in main_rows:
        step = int(row["step"])
        if step in saved:
            p0 = float(saved[step]["p0"])
            if int(row["phase_step"]) == 0:
                assert math.isclose(float(row["pressure"]), p0, abs_tol=1e-10)
            elif previous in saved:
                delta = float(saved[step]["impulse"]) - float(saved[previous]["impulse"])
                expected = p0 - 2 * delta / (4 * math.pi * 8 * (step - previous) * 0.125)
                assert math.isclose(float(row["pressure"]), expected, abs_tol=1e-10)
                wall_checks += 1
        previous = step
    assert wall_checks >= 1
    counts_path = args.work_dir / "roundtrip-counts.csv"
    analyze(
        output,
        "--radial-dr",
        "0.3",
        "--radial-counts",
        str(counts_path),
        "--include-equilibration",
        "--pressure-spheres",
        "2",
        "--first-step",
        "2",
        "--last-step",
        "7",
        "--overwrite",
        ranks=3,
    )
    count_fields = ["step", "r_lo", "r_hi", "n_p", "n_c"]
    count_rows = read_csv(counts_path, count_fields)
    assert list(dict.fromkeys(int(row["step"]) for row in count_rows)) == [2, 4, 5, 7]
    assert [int(row["step"]) for row in read_csv(pressure_csv(output), ["step", "p0", "p1"])] == [5, 7]
    for step in (2, 4, 5, 7):
        group = [r for r in count_rows if int(r["step"]) == step]
        assert sum(int(r["n_p"]) for r in group) == 7 and sum(int(r["n_c"]) for r in group) == 8

    fixture = args.work_dir / "radial-fixture.bp"
    invoke(["fixture", str(fixture)], binary=args.trajectory_check)
    expected_pairs = [[1, 2, 2, 1, 1], [2, 2, 2, 1]]
    expected_center = [[2, 2, 2, 2, 0], [3, 2, 2, 1]]
    mean_fields = ["r_lo", "r_hi", "f_p", "f_c"]
    mean_file = fixture.with_name("radial-fixture-radial.csv")
    for ranks in (1, 3):
        analyze(fixture, "--radial-dr", "0.5", "--radial-counts", str(counts_path), "--overwrite", ranks=ranks)
        counts = read_csv(counts_path, count_fields)
        for step in range(2):
            selected = [r for r in counts if int(r["step"]) == step]
            assert [int(r["n_p"]) for r in selected] == expected_pairs[step]
            assert [int(r["n_c"]) for r in selected] == expected_center[step]
        means = read_csv(mean_file, mean_fields)
        assert len(means) == 5
        for i, row in enumerate(means):
            a, b = float(row["r_lo"]), float(row["r_hi"])
            assert a == i / 2 and b == (i + 1) / 2
            group = [r for r in counts if r["r_lo"] == row["r_lo"]]
            for f, column in [("f_p", "n_p"), ("f_c", "n_c")]:
                assert math.isclose(
                    float(row[f]) * (b**3 - a**3), sum(int(r[column]) for r in group) / 2, abs_tol=1e-12
                )

    # A missing trailing per-frame bin has zero counts. Check the distinct
    # mean-only reduction and a partial-width shell ending exactly at the wall.
    analyze(fixture, "--radial-dr", "0.7", "--last-step", "0", "--overwrite", ranks=3)
    means = read_csv(mean_file, mean_fields)
    assert any(float(row["r_hi"]) == 2 for row in means)
    for field, integral in [("f_p", 7), ("f_c", 8)]:
        assert math.isclose(
            sum(float(r[field]) * (float(r["r_hi"]) ** 3 - float(r["r_lo"]) ** 3) for r in means), integral
        )
    for options in [
        ["--radial-dr", "0.5"],  # existing CSV
        ["--radial-dr", "0.5", "--first-step", "999", "--overwrite"],
        ["--radial-dr", "0.5", "--radial-counts", str(mean_file), "--overwrite"],
        ["--radial-dr", "0.5", "--radial-output", str(fixture / "md.idx"), "--overwrite"],
        ["--radial-dr", "0"],
        ["--radial-dr", "nan"],
        ["--radial-dr", "inf"],
        ["--radial-dr", "1e-300"],
        ["--pressure-spheres", "0"],
        ["--pressure-spheres", "2", "--radial-counts", str(counts_path)],
    ]:
        analyze(fixture, *options, success=False)

    alias = args.work_dir / "dataset-member.csv"
    alias.unlink(missing_ok=True)
    alias.hardlink_to(fixture / "md.idx")
    before = alias.read_bytes()
    failure = analyze(fixture, "--radial-dr", "0.5", "--radial-output", str(alias), "--overwrite", success=False)
    assert "must be different files" in failure.stderr and alias.read_bytes() == before

    output = args.work_dir / "benchmark.csv"
    invoke(
        ["--particles", "257", "--benchmark", "--benchmark-repeats", "2", "--output", str(output), "--overwrite"],
        ranks=2,
    )
    rows = read_csv(output, BENCHMARK_FIELDS)
    assert len(rows) == 2
    metadata = read_metadata(output)
    assert metadata["benchmark"] is True and metadata["particles"] == 257
    assert metadata["dump_every"] == 0 and not metadata["dump_output"]
    for row in rows:
        assert float(row["seconds"]) > 0
        assert float(row["distinct_pairs"]) == 257 * 256 / 2
        assert float(row["pairs_per_second"]) > 0
    print("CLI, output, and MPI/thread agreement tests passed")


if __name__ == "__main__":
    main()
