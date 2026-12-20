"""Driver configuration, metadata lifecycle, and MPI agreement."""

import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True)
    parser.add_argument("--mpiexec", required=True)
    parser.add_argument("--numproc-flag", required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    directory = args.work_dir / "metadata"
    directory.mkdir(parents=True, exist_ok=True)

    def run(*options, ok=True):
        result = subprocess.run(
            [args.mpiexec, args.numproc_flag, "2", args.binary, *options],
            cwd=directory,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert (result.returncode == 0) == ok, (options, result.stderr)
        return result

    metadata = directory / "bocp.json"
    csv = metadata.with_suffix(".csv")
    csv.unlink(missing_ok=True)
    base = dict(particles=8, gamma_target=7, dt=0.001, production_steps=5, equil_steps=0, seed=2**64 - 1)
    metadata.write_text(json.dumps(base))
    run()
    record = json.loads(metadata.read_text())
    assert record["driver_run"] is True and record["mpi_ranks"] == 2
    assert record["trajectory_schema"] == 1
    assert record["id"] == str(int(datetime.fromisoformat(record["start"].replace("Z", "+00:00")).timestamp()))
    assert 0 <= record["equilibration_start"] == record["production_start"] <= record["production_end"]
    assert record.items() >= base.items()
    csv.unlink()
    assert "--overwrite" in run(ok=False).stderr
    assert json.loads(metadata.read_text()) == record and not csv.exists()
    run("--gamma", "8", "--id", "from-cli", "--overwrite")
    assert json.loads(metadata.read_text())["id"] == "from-cli"
    assert json.loads(metadata.read_text())["gamma_target"] == 8

    source = directory / "parameters.json"
    source.write_text(json.dumps(dict(base, driver_run=False, id="from-json")))
    before = source.read_bytes()
    target = directory / "other.csv"
    target.unlink(missing_ok=True)
    target.with_suffix(".json").unlink(missing_ok=True)
    run("--metadata", source.name, "--output", target.name, "--steps", "2")
    assert source.read_bytes() == before
    assert json.loads(target.with_suffix(".json").read_text())["id"] == "from-json"
    assert json.loads(target.with_suffix(".json").read_text())["production_steps"] == 2
    run("--metadata", "missing.json", ok=False)
    run("--metadata", source.name, "--output", source.name, "--overwrite", ok=False)
    assert source.read_bytes() == before

    csv.unlink()
    for change in [
        dict(driver_run=1),
        dict(id=45),
        dict(id=""),
        dict(particles=-2),
        dict(seed=2**64),
        dict(dt="1"),
        dict(typo=2),
        dict(overwrite=True),
    ]:
        metadata.write_text(json.dumps(base | change))
        before = metadata.read_bytes()
        run(ok=False)
        assert metadata.read_bytes() == before and not csv.exists()
    metadata.write_text(json.dumps(dict(base, driver_run=False, min_distance=100, max_tries=1)))
    run(ok=False)
    partial = json.loads(metadata.read_text())
    assert partial["driver_run"] and "elapsed_seconds" not in partial
    assert "--overwrite" in run(ok=False).stderr
    run("--overwrite", "--min-distance", "0")
    assert json.loads(metadata.read_text())["elapsed_seconds"] > 0

    # A previous cut's actual count must not become the next requested count.
    metadata.write_text(
        json.dumps(dict(base, particles=1000, initialization="bcc", bcc_dx=0.125, bcc_dy=0.25, bcc_dz=0.375))
    )
    csv.unlink()
    run()
    bcc = json.loads(metadata.read_text())
    assert bcc["requested_particles"] == 1000 and bcc["particles"] != 1000
    run("--overwrite")
    repeated = json.loads(metadata.read_text())
    for name in ("particles", "requested_particles", "bcc_iterations", "bcc_dx", "bcc_dy", "bcc_dz", "id"):
        assert repeated[name] == bcc[name]


if __name__ == "__main__":
    main()
