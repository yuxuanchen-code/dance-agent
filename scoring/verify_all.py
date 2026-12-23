"""Recompute the archived benchmark and check the objective report results offline."""
import argparse
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=HERE / "recomputed",
                     help="Reusable output directory, default scoring/recomputed/")
    out = cli.parse_args().out.expanduser().resolve()
    repo = HERE.parent
    if out == repo or out == HERE or any(
        path == out or path in out.parents for path in (repo / "data", HERE / "seed42", HERE / "seed43")
    ):
        cli.error("Choose a separate output directory for the checks.")
    stages = [
        ("Rescore the 98 benchmark rows", "rescore.py", "--out", out),
        ("Check 72 report values independently", "check_report.py", "--csv", out / "checks.csv"),
        ("Summarize motion and retrieval controls", "controls.py"),
        ("Compare B with 16 fixed routines", "sensitivity.py", "--out", out / "sensitivity"),
    ]
    for i, (heading, script, *args) in enumerate(stages, 1):
        print(f"\n[{i}/{len(stages)}] {heading}", flush=True)
        try:
            result = subprocess.run([sys.executable, "-B", HERE / script, *args], check=False)
        except OSError as exc:
            cli.exit(2, f"Could not run {script}. {exc}\n")
        if result.returncode:
            cli.exit(result.returncode, f"Stopped at {script}. Check the messages above.\n")
    print(f"\nAll checks passed. See {out} for the tables, comparison chart and audit CSV.")


if __name__ == "__main__":
    main()
