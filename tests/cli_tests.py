"""End-to-end regression checks; artifacts live in the explicit CMake build tree."""

import argparse
import csv
import json
import math
import shutil
import subprocess
from itertools import pairwise
from pathlib import Path

import adios2
import numpy as np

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
    for field in ["fast_math", "dump_async", "benchmark"]:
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
    args.work_dir = args.work_dir / "cli"
    args.work_dir.mkdir(parents=True, exist_ok=True)

    def invoke(options, ranks=1, success=True, binary=args.binary):
        command = [args.mpiexec, args.numproc_flag, str(ranks), binary, *options]
        result = subprocess.run(command, text=True, capture_output=True, timeout=30)
        if (result.returncode == 0) != success:
            raise AssertionError(f"Unexpected exit {result.returncode}: {command}\n{result.stdout}\n{result.stderr}")
        return result

    def analyze(output, *options, ranks=1, success=True):
        return invoke([str(output.with_suffix(".bp")), *options], ranks, success, binary=args.analyzer)

    def profile_path(path, suffix):
        return path.with_name(path.stem + "-" + suffix)

    def read_analysis(path):
        assert (path / "md.idx").is_file()
        with adios2.FileReader(str(path)) as reader:
            assert reader.num_steps() == 1
            arrays = {name: reader.read(name) for name in reader.available_variables()}
            attrs = {name: reader.read_attribute(name) for name in reader.available_attributes()}
        assert attrs["analysis_schema"] == 2 and attrs["trajectory_schema"] == 1
        assert attrs["analysis_schema"].dtype == attrs["trajectory_schema"].dtype == "uint32"
        return arrays, attrs

    def group(items, prefix):
        return {key.removeprefix(prefix + "/"): value for key, value in items.items() if key.startswith(prefix + "/")}

    def bp_frames(dataset):
        f, attrs = read_analysis(dataset)
        n = attrs["frames"]
        assert f["step"].shape == f["phase"].shape == (n,)
        assert f["step"].dtype == "uint64" and f["phase"].dtype == "uint8"
        columns = {key: f[key].tolist() for key in ("step", "phase")}
        if system := group(f, "whole_system"):
            assert set(system) == set(SIMULATION_FIELDS[2:-1])
            for name, data in system.items():
                assert data.shape == (n,)
                assert data.dtype == ("uint64" if name == "phase_step" else "float64")
                columns[name] = data.tolist()
        if spheres := group(f, "spheres"):
            radii = spheres["radii"]
            assert radii[0] == attrs["radius"] and all(a > b for a, b in pairwise(radii))
            for name, data in spheres.items():
                if name != "radii":
                    assert data.dtype == "float64" and data.shape == (n, len(radii))
                    columns["sphere_" + name] = data.tolist()
        for key, name in (
            ("f_p/counts", "fp_counts"),
            ("f_c/counts", "fc_counts"),
            ("g/cab", "g_cab"),
            ("g/mab", "g_mab"),
        ):
            if key in f:
                assert f[key].dtype == "uint64" and f[key].shape[0] == n
                columns[name] = f[key].tolist()
        return [dict(zip(columns, values, strict=True)) for values in zip(*columns.values(), strict=True)]

    def analysis_frames(output):
        return bp_frames(profile_path(output, "analysis.bp"))

    def check_metadata(output):
        metadata = read_metadata(output)
        _, attrs = read_analysis(profile_path(output, "analysis.bp"))
        for name, value in metadata.items():
            if name != "elapsed_seconds":
                assert attrs[name] == value, (name, attrs[name], value)
        assert 0 <= attrs["equilibration_start"] <= attrs["production_start"] <= attrs["production_end"]
        for suffix in ("analysis.json", "whole-system.csv", "analysis.h5"):
            assert not profile_path(output, suffix).exists()

    def check_system_rows(offline, driver):
        for actual, expected in zip(offline, driver, strict=True):
            assert actual["phase"] == int(expected["phase"] == "production")
            for field in ("step", "phase_step", "time"):
                assert actual[field] == float(expected[field])
            for field in SIMULATION_FIELDS[4:-1]:
                assert math.isclose(actual[field], float(expected[field]), abs_tol=3e-11, rel_tol=3e-11), (
                    actual["step"],
                    field,
                )

    assert "--particles" in invoke(["--help"], ranks=2).stdout
    analyzer_help = invoke(["--help"], ranks=2, binary=args.analyzer).stdout
    assert analyzer_help.count("Usage:") == 1 and "--ik-shells" in analyzer_help and "--ik-algorithm" in analyzer_help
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
        analyze(output, "--whole-system", "--pressure-spheres", "3", "--overwrite", ranks=ranks)
        assert metadata["mpi_ranks"] == ranks and metadata["omp_threads_per_rank"] == threads
        assert metadata["seed"] == 13 and metadata["benchmark"] is False
        pressure_rows = analysis_frames(output)
        assert not profile_path(output, "pressure.csv").exists()
        production_rows = [row for row in rows if row["phase"] == "production"]
        check_metadata(output)
        check_system_rows(pressure_rows, production_rows)
        assert [int(row["step"]) for row in pressure_rows] == [5, 9, 13, 14]
        assert len(pressure_rows) == len(production_rows)
        for row, pressure in zip(production_rows, pressure_rows, strict=True):
            assert int(row["step"]) == pressure["step"]
            assert pressure["phase"] == 1
            assert pressure["sphere_pressure"][0] == pressure["sphere_pressure_restricted"][0]
            energy_pressure = (
                2 * float(row["kinetic_per_ion"])
                + float(row["pair_per_ion"])
                - 2 * float(row["background_per_ion"])
                - 5 * float(row["background_self_per_ion"])
            ) / (4 * math.pi)
            assert math.isclose(pressure["sphere_pressure"][0], energy_pressure, rel_tol=3e-11, abs_tol=3e-11)
            assert float(row["pressure"]) <= energy_pressure + 3e-11
            if int(row["phase_step"]) == 0:
                assert math.isclose(float(row["pressure"]), energy_pressure, rel_tol=3e-11, abs_tol=3e-11)
            assert all(math.isfinite(v) for v in pressure["sphere_pressure"])
        if pressure_reference is not None:
            for expected, row in zip(pressure_reference, pressure_rows, strict=True):
                for p, q in zip(row["sphere_pressure"], expected["sphere_pressure"], strict=True):
                    assert math.isclose(p, q, rel_tol=3e-11, abs_tol=3e-11)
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
        [*base, "--dump-async"],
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
            pressure_rows = analysis_frames(output)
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
                assert math.isclose(pressure["sphere_pressure"][0], energy_pressure, rel_tol=3e-11, abs_tol=3e-11)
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
    pressure_rows = analysis_frames(output)
    check_metadata(output)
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
    roundtrip_options = [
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
        "--threads",
        "1",
    ]
    invoke(
        [
            *roundtrip_options,
            "--sample-every",
            "3",
            "--dump-every",
            "2",
            "--dump-equilibration",
            "--dump-async",
            "--output",
            str(output),
            "--overwrite",
        ]
    )
    assert read_metadata(output)["dump_async"]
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

    # Sample an independent driver run at the dump cadence, including the short final interval.
    matched = args.work_dir / "matched-samples.csv"
    invoke([*roundtrip_options, "--sample-every", "2", "--output", str(matched), "--overwrite"])
    reference_samples = [
        row
        for row in read_csv(matched, SIMULATION_FIELDS)
        if not (row["phase"] == "equilibration" and row["step"] == "5")
    ]
    analyze(output, "--whole-system", "--include-equilibration", "--overwrite", ranks=3)
    check_metadata(output)
    system_rows = analysis_frames(output)
    check_system_rows(system_rows, reference_samples)
    # A one-frame selection still uses the preceding dump's impulse. Pick a frame with a wall hit.
    hit = next(
        row
        for row in system_rows
        if row["phase"] == 1 and float(row["pressure"]) < float(saved[int(row["step"])]["p0"]) - 1e-8
    )
    prefix = args.work_dir / "single-dump"
    analyze(
        output,
        "--whole-system",
        "--first-step",
        str(hit["step"]),
        "--last-step",
        str(hit["step"]),
        "--output-prefix",
        str(prefix),
        "--overwrite",
    )
    assert analysis_frames(prefix) == [hit]

    def verify_profiles(path, steps):
        """Reconstruct normalized values independently from per-frame counts and edges."""
        f, attrs = read_analysis(profile_path(path, "analysis.bp"))
        summary = {k: attrs[k] for k in ("frames", "radius")}
        for key in ("f_p", "f_c", "g"):
            if profile_data := group(f, key):
                summary[key] = group(attrs, key)
                for name in ("bin_edges", "values"):
                    assert profile_data[name].dtype == "float64"
                    summary[key][name] = profile_data[name].tolist()
                if key == "g":
                    for name in ("cab", "mab"):
                        assert profile_data[name + "_total"].dtype == "uint64"
                        summary[key][name] = profile_data[name + "_total"].tolist()
        assert summary["frames"] == len(steps) and summary["radius"] == 2
        assert "pressure_radii_over_R" not in summary
        frames = analysis_frames(path)
        assert [row["step"] for row in frames] == steps
        rows_by_profile = {}
        for profile in ("f_p", "f_c", "g"):
            if profile not in summary:
                continue
            data = summary[profile]
            edges = data["bin_edges"]
            assert edges[0] == 0 and all(a < b for a, b in pairwise(edges))
            bins = len(edges) - 1
            names = {"f_p": ["fp_counts"], "f_c": ["fc_counts"], "g": ["g_cab", "g_mab"]}[profile]
            counts = [row[name] for row in frames for name in names]
            assert all(len(r) == bins and all(type(x) is int and x >= 0 for x in r) for r in counts)
            if profile == "g":
                numerators = list(map(sum, zip(*counts[::2], strict=True)))
                samples = list(map(sum, zip(*counts[1::2], strict=True)))
                assert data["cab"] == numerators and data["mab"] == samples
            else:
                assert all(sum(row) == (7 if profile == "f_p" else 8) for row in counts)
                numerators = list(map(sum, zip(*counts, strict=True)))
                samples = [len(steps)] * bins
            volumes = [b**3 - a**3 for a, b in pairwise(edges)]
            for value, n, m, volume in zip(data["values"], numerators, samples, volumes, strict=True):
                if m == 0:
                    assert math.isnan(value) and n == 0
                else:
                    assert math.isclose(value, n / (m * volume), rel_tol=1e-14)
            rows_by_profile[profile] = counts
        return summary, rows_by_profile

    analyze(
        output,
        "--radial-dr",
        "0.3",
        "--g-dr",
        "0.1",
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
    verify_profiles(output, [2, 4, 5, 7])
    with adios2.FileReader(str(profile_path(output, "analysis.bp"))) as reader:
        for name in ("step", "f_c/counts", "spheres/pressure", "g/cab"):
            blocks = reader.all_blocks_info(name)[0]
            assert {int(block["WriterID"]) for block in blocks} == {0, 1, 2}
    for row in analysis_frames(output):
        for key, values in row.items():
            if key.startswith("sphere_"):
                assert all(math.isnan(value) == (row["phase"] == 0) for value in values)
    f, attrs = read_analysis(profile_path(output, "analysis.bp"))
    assert (attrs["first_step"], attrs["last_step"], attrs["include_equilibration"]) == (2, 7, 1)
    assert not group(f, "ik")

    # Three 300k-bin rows fit in each rank's 8 MiB block. The last row
    # requires a second collective write with an idle rank.
    analyze(output, "--include-equilibration", "--last-step", "11", "--fc-bins", "300000", "--overwrite", ranks=2)
    with adios2.FileReader(str(profile_path(output, "analysis.bp"))) as reader:
        assert reader.num_steps() == 1
        assert reader.read("step").tolist() == [0, 2, 4, 5, 7, 9, 11]
        assert len(reader.all_blocks_info("f_c/counts")[0]) == 3
        counts = reader.read("f_c/counts")
        assert counts.shape == (7, 300000) and np.all(counts.sum(axis=1) == 8)
        np.testing.assert_allclose(
            reader.read("f_c/values") * np.diff(reader.read("f_c/bin_edges") ** 3), counts.mean(axis=0), rtol=1e-9
        )

    # Compare the same mixed phase window with one and three MPI ranks. The
    # shell trace integrates to the pair virial and twice the kinetic energy.
    mixed = args.work_dir / "ik.bp"
    ik_flags = ["--ik-shells", "32", "--include-equilibration", "--first-step", "2", "--last-step", "7", "--overwrite"]
    analyze(
        output,
        *ik_flags,
        "--analysis-output",
        str(mixed),
        "--whole-system",
        "--pressure-spheres",
        "2",
        "--fc-bins",
        "32",
        "--fp-dr",
        "0.3",
        "--g-dr",
        "0.1",
    )
    f, attrs = read_analysis(mixed)
    assert {key.split("/")[0] for key in f} == {"step", "phase", "whole_system", "spheres", "f_c", "f_p", "g", "ik"}
    assert f["step"].tolist() == [2, 4, 5, 7] and f["phase"].tolist() == [0, 0, 1, 1]
    ik = group(f, "ik")
    assert attrs["ik/algorithm"] == "direct" and "ik/chebyshev_terms" not in attrs
    assert attrs["ik/dr"] == attrs["radius"] / 32
    edges = ik["bin_edges"]
    volumes = ik["shell_volumes"]
    np.testing.assert_array_equal(edges, f["f_c/bin_edges"])
    np.testing.assert_allclose(volumes, 4 * math.pi / 3 * np.diff(edges**3), rtol=1e-13)
    direct = {}
    for axis in ("rr", "tt"):
        for name in ("kinetic_", "pair_", "pressure_"):
            field = ik[name + axis]
            assert field.shape == (4, 32) and field.dtype == "float64"
            direct[name + axis] = field
            assert np.all(np.isfinite(field)) and np.all(field >= 0)
        np.testing.assert_array_equal(direct["pressure_" + axis], direct["kinetic_" + axis] + direct["pair_" + axis])
    for name, factor in (("kinetic", 2), ("pair", 1)):
        total = (direct[name + "_rr"] + 2 * direct[name + "_tt"]) @ volumes
        np.testing.assert_allclose(
            total, factor * attrs["particles"] * f["whole_system/" + name + "_per_ion"], rtol=2e-12
        )

    analyze(output, *ik_flags, "--analysis-output", str(mixed), "--ik-algorithm", "accelerated", ranks=3)
    f, attrs = read_analysis(mixed)
    assert {key.split("/")[0] for key in f} == {"step", "phase", "ik"}
    assert attrs["ik/algorithm"] == "accelerated" and attrs["ik/chebyshev_terms"] == 16
    for key, expected in direct.items():
        np.testing.assert_allclose(f["ik/" + key], expected, rtol=1e-10, atol=2e-12)

    for mode in ("unsupported", "conflict"):
        invalid_bp = args.work_dir / (mode + ".bp")
        invoke([mode, str(invalid_bp)], binary=args.trajectory_check)
        failure = analyze(invalid_bp, "--fc-bins", "2", "--overwrite", success=False)
        assert "Unsupported BOCP trajectory schema" in failure.stderr
        assert not profile_path(invalid_bp, "analysis.bp").exists()

    fixture = args.work_dir / "radial-fixture.bp"
    invoke(["fixture", str(fixture)], binary=args.trajectory_check)
    previous = None
    for ranks in (1, 3):
        analyze(
            fixture,
            "--radial-dr",
            "0.7",
            "--fc-dr",
            "pressure",
            "--pressure-spheres",
            "4",
            "--fp-dr",
            "0.5",
            "--g-dr",
            "0.5",
            "--overwrite",
            ranks=ranks,
        )
        summary, counts = verify_profiles(fixture, [0, 1])
        assert counts["f_p"] == [[1, 2, 2, 1, 1], [2, 2, 2, 1, 0]]
        assert counts["f_c"] == [[2, 2, 2, 2], [3, 2, 2, 1]]
        # The first shell has references but no neighbors. At b=2 only the origin qualifies.
        # References exactly b from the wall qualify. Separations exactly a enter [a,b).
        assert counts["g"] == [[0, 6, 4, 0], [6, 4, 2, 0], [0, 10, 6, 2], [7, 5, 3, 1]]
        assert summary["g"]["mode"] == "border" and summary["g"]["s_max"] == 2
        assert summary["f_c"]["dr"] == summary["f_p"]["dr"] == summary["g"]["dr"] == 0.5
        frames = analysis_frames(fixture)
        for frame in frames:
            x = [0.5, -0.5, -2, 1.5, -1.5, 1, -1, 2 if frame["step"] == 0 else 0]
            for k, radius in enumerate((2, 1.5, 1, 0.5)):
                inside = [i for i in range(len(x)) if abs(x[i]) <= radius]
                kinetic = sum(i**2 for i in inside)
                ion_ion = sum(1 / abs(x[i] - x[j]) for i in inside for j in inside if j > i)
                background = -sum(x[i] ** 2 for i in inside)
                restricted = sum(
                    x[i] * (x[i] - x[j]) / abs(x[i] - x[j]) ** 3 for i in inside for j in range(len(x)) if i != j
                )
                assert math.isclose(frame["sphere_ion_ion_restricted"][k], restricted, abs_tol=1e-12)
                assert math.isclose(
                    frame["sphere_pressure_restricted"][k],
                    (kinetic + restricted + background) / (4 * math.pi * radius**3),
                    abs_tol=1e-12,
                )
                assert frame["sphere_kinetic"][k] == kinetic
                assert math.isclose(frame["sphere_ion_ion"][k], ion_ion, abs_tol=1e-12)
                assert frame["sphere_ion_background"][k] == background
                assert math.isclose(
                    frame["sphere_pressure"][k], (kinetic + ion_ion + background) / (4 * math.pi * radius**3)
                )
        if previous is not None:
            assert frames == previous
        previous = frames
        assert all(not profile_path(fixture, name).exists() for name in ("fp.csv", "fc.csv", "g.csv", "pressure.csv"))

    aligned_density = summary["f_c"]
    analyze(fixture, "--fc-bins", "4", "--overwrite")
    density, _ = verify_profiles(fixture, [0, 1])
    assert set(density) == {"radius", "frames", "f_c"} and density["f_c"] == aligned_density
    saved_density = analysis_frames(fixture)
    assert all(set(row) == {"step", "phase", "fc_counts"} for row in saved_density)

    # A later analysis can use its own frame window and output files.
    separate = args.work_dir / "independent-profiles"
    separate.mkdir(exist_ok=True)
    prefix = separate / "run.bulk"
    bulk = separate / "run.bulk.bp"
    analyze(
        fixture,
        "--g-dr",
        "0.5",
        "--first-step",
        "1",
        "--output-prefix",
        str(prefix),
        "--pressure-spheres",
        "2",
        "--overwrite",
    )
    bulk_summary, _ = verify_profiles(bulk, [1])
    assert set(bulk_summary) == {"radius", "frames", "g"} and "sphere_pressure" in analysis_frames(bulk)[0]
    assert analysis_frames(fixture) == saved_density
    failure = analyze(fixture, "--g-dr", "0.5", "--output-prefix", str(prefix), success=False)
    assert "--output-prefix" in failure.stderr and "--overwrite" in failure.stderr
    custom = separate / "custom.bp"
    analyze(
        fixture,
        "--pressure-spheres",
        "1",
        "--output-prefix",
        str(prefix),
        "--analysis-output",
        str(custom),
        "--overwrite",
    )
    assert len(bp_frames(custom)) == 2
    failure = analyze(fixture, "--fp-dr", "1", "--output-prefix", str(fixture / "inside"), "--overwrite", success=False)
    assert "must be different files" in failure.stderr

    analyze(
        fixture,
        "--fp-dr",
        "0.5",
        "--fc-dr",
        "0.7",
        "--g-dr",
        "0.4",
        "--g-mode",
        "core",
        "--g-smax",
        "1",
        "--first-step",
        "1",
        "--overwrite",
    )
    summary, counts = verify_profiles(fixture, [1])
    assert counts["f_p"] == [[2, 2, 2, 1]] and summary["f_p"]["bin_edges"][-1] == 2
    assert summary["f_c"]["bin_edges"] == [0, 0.7, 1.4, 2]
    assert summary["g"]["bin_edges"] == [0, 0.4, 0.8, 1] and summary["g"]["core_radius"] == 2
    assert counts["g"] == [[0, 10, 0], [5, 5, 5]]

    analyze(
        fixture, "--g-dr", "0.5", "--g-mode", "core", "--g-smax", "1", "--g-core-radius", "1.5", "--overwrite", ranks=2
    )
    summary, counts = verify_profiles(fixture, [0, 1])
    assert summary["g"]["mode"] == "core" and summary["g"]["core_radius"] == 1.5
    assert counts["g"] == [[0, 2], [2, 2], [0, 6], [3, 3]]

    analyze(fixture, "--g-dr", "0.5", "--last-step", "0", "--overwrite")
    summary, _ = verify_profiles(fixture, [0])
    assert summary["g"]["values"][0] == 0 and math.isnan(summary["g"]["values"][-1])

    analyze(fixture, "--g-dr", "0.5", "--g-mode", "core", "--g-smax", "2", "--last-step", "0", "--overwrite")
    summary, _ = verify_profiles(fixture, [0])
    assert len(summary["g"]["values"]) == 4 and all(map(math.isnan, summary["g"]["values"]))

    analyze(fixture, "--radial-dr", "0.7", "--fc-bins", "3", "--overwrite")
    summary, _ = verify_profiles(fixture, [0, 1])
    assert summary["f_p"]["bin_edges"] == [0, 0.7, 1.4, 2, 2.7]
    assert summary["f_c"]["bin_edges"] == [0, 2 / 3, 4 / 3, 2]

    for options in [
        ["--fp-dr", "0.5"],  # existing outputs
        ["--ik-shells", "0", "--overwrite"],
        ["--ik-shells", "-1", "--overwrite"],
        ["--ik-shells", "4", "--ik-algorithm", "unknown", "--overwrite"],
        ["--whole-system", "--ik-algorithm", "direct", "--overwrite"],
        ["--fp-dr", "0.5", "--fp-dr", "0.1", "--overwrite"],
        ["--radial-dr", "0.5", "--first-step", "999", "--overwrite"],
        ["--fc-dr", "pressure"],
        ["--fc-dr", "1", "--fc-bins", "2"],
        ["--radial-dr", "0"],
        ["--radial-dr", "nan"],
        ["--g-dr", "inf"],
        ["--radial-dr", "1e-300"],
        ["--pressure-spheres", "0"],
        ["--fc-bins", "0"],
        ["--g-dr", "0.5", "--g-smax", "3"],
        ["--g-dr", "0.5", "--g-mode", "invalid"],
        ["--g-dr", "0.5", "--g-mode", "core"],
        ["--g-dr", "0.5", "--g-core-radius", "1.5"],
        ["--g-dr", "0.5", "--g-mode", "core", "--g-smax", "2", "--g-core-radius", "1"],
        ["--g-dr", "0.5", "--g-mode", "core", "--g-smax", "2", "--g-core-radius", "3"],
        ["--fc-dr", "0.5", "--g-smax", "1"],
    ]:
        analyze(fixture, *options, success=False)
    for old in ("--radial-counts", "--radial-output", "--pressure-output"):
        failure = analyze(fixture, "--radial-dr", "1", old, "old.csv", success=False)
        assert "was replaced" in failure.stderr

    alias = profile_path(fixture, "analysis.bp")
    member = alias / "md.idx"
    member.unlink()
    member.hardlink_to(fixture / "md.idx")
    before = member.read_bytes()
    failure = analyze(fixture, "--g-dr", "0.5", "--overwrite", ranks=2, success=False)
    assert "linked BP member" in failure.stderr and member.read_bytes() == before
    shutil.rmtree(alias)
    alias.hardlink_to(fixture / "md.idx")
    before = alias.read_bytes()
    failure = analyze(fixture, "--g-dr", "0.5", "--overwrite", success=False)
    assert "must be different files" in failure.stderr and alias.read_bytes() == before
    alias.unlink()
    failure = analyze(fixture, "--whole-system", "--analysis-output", str(fixture), "--overwrite", success=False)
    assert "must be different files" in failure.stderr and (fixture / "md.idx").read_bytes() == before

    output = args.work_dir / "benchmark.csv"
    invoke(
        ["--particles", "257", "--benchmark", "--benchmark-repeats", "2", "--output", str(output), "--overwrite"],
        ranks=2,
    )
    rows = read_csv(output, BENCHMARK_FIELDS)
    assert len(rows) == 2
    metadata = read_metadata(output)
    assert all(key not in metadata for key in ("equilibration_start", "production_start", "production_end"))
    assert metadata["benchmark_repeats"] == 2
    assert metadata["benchmark"] is True and metadata["particles"] == 257
    assert metadata["dump_every"] == 0 and not metadata["dump_output"]
    for row in rows:
        assert float(row["seconds"]) > 0
        assert float(row["distinct_pairs"]) == 257 * 256 / 2
        assert float(row["pairs_per_second"]) > 0
    print("CLI, output, and MPI/thread agreement tests passed")


if __name__ == "__main__":
    main()
