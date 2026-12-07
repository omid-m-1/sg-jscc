"""Reproduce SG-JSCC from random initialization in a new output directory."""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
VARIANTS = (
    "uniform", "weighted", "sus_weighted", "project", "logical",
    "fisher", "fisher_diag", "fisher_noinput", "fisher_add", "logical_noinput", "logical_add",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", choices=("pilot", "smoke"), default="pilot")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--mwpm", choices=("required", "auto", "off"))
    parser.add_argument("--distances", type=int, nargs="+", choices=(3, 7, 15, 19))
    parser.add_argument("--seed-base", type=int, default=5101)
    parser.add_argument("--p", type=float, default=.10)
    parser.add_argument("--r", type=float, default=.095)
    parser.add_argument("--global-rate", type=float, default=.099)
    parser.add_argument("--shots-per-group", "--small-n-global", type=int)
    args = parser.parse_args()
    if not 0 < args.p < .5:
        parser.error("The marginal phase-error probability p must be between zero and 0.5.")
    if not all(0 <= rate <= args.p for rate in (args.r, args.global_rate)):
        parser.error("Pair-fault rates must be between zero and p.")
    if args.workers < 1 or (args.shots_per_group is not None and args.shots_per_group < 1):
        parser.error("Workers and sample counts must be positive.")
    if args.distances and len(set(args.distances)) != len(args.distances):
        parser.error("Distances must be unique.")
    smoke = args.profile == "smoke"
    mwpm = args.mwpm or ("off" if smoke else "required")
    modules = ["numpy", "scipy", "numba", "networkx", "torch"]
    if mwpm == "required":
        modules.append("pymatching")
    missing = [name for name in modules if importlib.util.find_spec(name) is None]
    if missing:
        parser.error(f"Missing dependencies: {', '.join(missing)}. Install requirements.txt.")
    run = args.out.resolve()
    run.mkdir(parents=True)
    logs = run / "logs"
    logs.mkdir()
    distances = args.distances or ([3, 7] if smoke else [3, 7, 15, 19])
    source_distances = [7] if smoke else [7, 15, 19, 35]
    point_distances = [7] if smoke else [7, 15, 19]
    variants = ["logical", "logical_noinput"] if smoke else VARIANTS
    backend = ["--p", args.p, "--r", args.r]
    model_paths = [
        "--legacy", ROOT / "legacy", "--models", run / "logical_models",
        "--point", run / "complement_models/point.pt",
    ]

    def stage(label, script, *arguments):
        log = logs / f"{label}.log"
        command = [sys.executable, str(ROOT / script), *map(str, arguments)]
        print(f"{label} → {log}", flush=True)
        with log.open("w") as stream:
            print(json.dumps(command), file=stream, flush=True)
            result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"{label} failed. See {log}")

    stage("01_initial_model", "source/neural_joint.py", "--out", run / "initial",
          "--train-distances", *([7] if smoke else [7, 19, 35]), *backend,
          "--train-shots", 2 if smoke else 500, "--val-shots", 1 if smoke else 100,
          "--epochs", 1 if smoke else 8)
    stage("02_unrolled_model", "source/neural_logical.py", "--init", run / "initial",
          "--out", run / "logical_models", "--only", "unrolled_joint_bit",
          "--train-distances", *([7] if smoke else [3, 7, 15, 19]), *backend,
          "--train-shots", 2 if smoke else 200, "--val-shots", 1 if smoke else 40,
          "--epochs", 1 if smoke else 4)
    stage("03_source_examples", "source/neural_completion.py", "run", "--condition", "train",
          "--models", run / "logical_models", "--out", run / "source_examples",
          "--distances", *point_distances, "--seeds", *([30001, 30011] if smoke else [30001, 30007, 30011]),
          "--n", 1 if smoke else 40, "--workers", args.workers, "--mwpm", "off", *backend)
    stage("04_point_model", "source/complementary_orbit.py", "--input", run / "source_examples",
          "--init", run / "logical_models/unrolled_joint_bit.pt", "--out", run / "complement_models",
          "--only", "point", "--distances", *point_distances, "--epochs", 1 if smoke else 4, *backend)
    for distance in source_distances:
        stage(f"05_features_d{distance}", "source/fisher_candidate.py", "data",
              *model_paths, *backend, "--d", distance, "--out", run / "sus_data",
              "--n", 2 if smoke else 350, "--val", 1 if smoke else 100, "--cal", 1 if smoke else 80)
    stage("06_train", "source/fisher_candidate.py", "train", "--data", run / "sus_data",
          "--out", run / "fisher_compare", "--distances", *source_distances,
          "--epochs", 1 if smoke else 12, "--variants", *variants)
    stage("07_calibrate", "source/fisher_candidate.py", "calibrate", *model_paths, *backend,
          "--data", run / "sus_data", "--fields", run / "fisher_compare", "--distances", *source_distances)
    shots = args.shots_per_group if args.shots_per_group is not None else (1 if smoke else 100)
    stage("08_benchmark", "run_benchmark.py", "--run-dir", run, "--out", run / "benchmark",
          "--distances", *distances, "--workers", args.workers, "--mwpm", mwpm, *backend,
          "--seed-base", args.seed_base, "--seed-count", 1 if smoke else 5,
          "--shots-per-group", shots, "--global-rate", args.global_rate)
    print(f"Results: {run / 'benchmark'}")


if __name__ == "__main__":
    main()
