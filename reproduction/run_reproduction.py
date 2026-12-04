"""Build the complete review packet's tables and figures in a chosen directory."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output.resolve()
    tables, extended, ap, theory, figures = (
        str(output / name) for name in ("rebuilt_tables", "rebuilt_extended", "rebuilt_ap", "rebuilt_theory", "figures"))
    commands = [
        ["rebuild_tables.py", "--output", tables],
        ["rebuild_figures.py", "--tables", tables, "--output", figures],
        ["rebuild_extended_evidence.py", "--output", extended, "--base-tables", tables, "--figures", figures],
        ["rebuild_ap_tables.py", "--output", ap],
        ["check_ap_certificate.py"],
        ["rebuild_reference_theory.py", "--output", theory],
        ["plot_reference_theory.py", "--table", str(Path(theory) / "gaussian_stage_losses.csv"),
         "--output", figures],
    ]
    environment = dict(os.environ, MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
    for script, *arguments in commands:
        print(f"Running {script}", flush=True)
        subprocess.run([sys.executable, "-X", "utf8", script, *arguments], cwd=ROOT,
                       env=environment, check=True, timeout=90)


if __name__ == "__main__":
    main()
