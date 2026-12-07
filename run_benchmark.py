"""Generate fresh benchmark samples and summarize their measured failures."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
EVALUATOR = ROOT / "source" / "fisher_candidate.py"
SEED_OFFSETS = (0, 6, 12, 18, 22)
DISTANCES = (3, 7, 15, 19)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Directory containing trained models")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--distances", nargs="+", type=int, choices=DISTANCES, default=DISTANCES)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--mwpm", choices=("required", "auto", "off"), default="required")
    parser.add_argument("--seed-base", type=int, default=5101)
    parser.add_argument("--seed-count", type=int, choices=range(1, 6), default=5)
    parser.add_argument("--shots-per-group", "--small-n-global", type=int, default=100)
    parser.add_argument("--p", type=float, default=.10)
    parser.add_argument("--r", type=float, default=.095)
    parser.add_argument("--global-rate", type=float, default=.099)
    args = parser.parse_args()
    if not 0 < args.p < .5:
        parser.error("The marginal phase-error probability p must be between zero and 0.5.")
    if not all(0 <= rate <= args.p for rate in (args.r, args.global_rate)):
        parser.error("Pair-fault rates must be between zero and p.")
    run = args.run_dir.resolve()
    out = args.out.resolve()
    shared = [
        "--models", str(run / "logical_models"),
        "--point", str(run / "complement_models" / "point.pt"),
        "--fields", str(run / "fisher_compare"),
        "--legacy", str(ROOT / "legacy"),
        "--p", str(args.p), "--r", str(args.r), "--mwpm", args.mwpm,
    ]
    for path in (run / "logical_models/unrolled_joint_bit.pt",
                 run / "complement_models/point.pt",
                 run / "fisher_compare/scales.json"):
        if not path.is_file():
            parser.error(f"Missing {path}. Generate models with reproduce.py first.")
    if args.workers < 1 or args.shots_per_group < 1:
        parser.error("Workers and sample counts must be positive.")
    if len(set(args.distances)) != len(args.distances):
        parser.error("Distances must be unique.")
    out.mkdir(parents=True)
    folder = out / "global"
    folder.mkdir()
    jobs = []
    for distance in args.distances:
        for offset in SEED_OFFSETS[:args.seed_count]:
            seed = args.seed_base + offset
            dest = folder / f"d{distance}_s{seed}.json"
            command = [
                sys.executable, str(EVALUATOR), "single", *shared,
                "--d", str(distance), "--seed", str(seed), "--condition", "global",
                "--original-sampling", "--n", str(args.shots_per_group),
                "--rt", str(args.global_rate), "--out", str(dest),
            ]
            jobs.append((dest, command))

    def run_job(job):
        dest, command = job
        log = dest.with_suffix(".log")
        with log.open("w") as stream:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"Benchmark failed. See {log}")
        print(dest, flush=True)

    with ThreadPoolExecutor(args.workers) as executor:
        list(executor.map(run_job, jobs))
    subprocess.run([sys.executable, str(EVALUATOR), "summarize", str(folder)], check=True)


if __name__ == "__main__":
    main()
