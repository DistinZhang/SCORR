"""Experiment paths and CSV I/O."""
from pathlib import Path
import argparse
import csv
import gzip
import os
import tempfile

ROOT = Path(__file__).resolve().parents[1]
JOBS = ROOT / "experiment_jobs"
MAIN, ABL, TRANS, SENS = [
    JOBS / name / "results" for name in
    ("baseline_comparison", "ablation", "transport", "sensitivity")
]
BASE = ROOT / "baseline"
VARIANTS = {"I": "GI", "A": "MR", "B": "SS", "C": "DR", "D": "LR"}
csv.field_size_limit(100_000_000)


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def key(r):
    return r["cost"], r["budget_ratio"], r["network"]


def output_root(path):
    destination = Path(path).expanduser().resolve()
    allowed = (MAIN, ABL, TRANS, SENS, ROOT, *BASE.glob("*/results"))
    if destination.is_relative_to(ROOT) and not any(destination.is_relative_to(p/"reruns") for p in allowed):
        raise ValueError("Inside the project, write only to reruns/ directories.")
    destination.mkdir(exist_ok=True, parents=True)
    return destination


def new_output(folder, name, output=None):
    if output:
        target = output_root(output) / folder.parent.name / name
        output_root(target)
        return target
    destination = output_root(os.environ.get("SCORR_OUT", folder / "reruns"))
    return Path(tempfile.mkdtemp(prefix=name + "-", dir=destination))


def analysis_args(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--input", type=Path, help="Run directory created with --output")
    parser.add_argument("--output", type=Path, help="Directory for generated tables or figures")
    args = parser.parse_args()
    if args.input is not None:
        args.input = args.input.expanduser().resolve()
        if not args.input.is_dir():
            parser.error(f"Missing run directory: {args.input}")
        print(f"Reading reruns: {args.input}")
    return args


def run_folder(section, source=None):
    if source is None:
        return section/"multiseed" if section in (MAIN, ABL) else section
    folder = source/section.parent.name
    if not (folder/"results.csv").is_file() or (folder/".pending").exists():
        raise ValueError(f"Missing or interrupted run: {folder}. No archived runs substituted.")
    return folder


def figure_font():
    from matplotlib import font_manager

    if os.getenv("SCORR_FONTS"):
        for path in sorted(Path(os.environ["SCORR_FONTS"]).expanduser().iterdir()):
            if path.suffix.lower() == ".ttf" and path.name.lower().startswith("times"):
                font_manager.fontManager.addfont(path)
    available = {f.name for f in font_manager.fontManager.ttflist}
    family = next(f for f in ("Times New Roman", "Liberation Serif", "STIXGeneral") if f in available)
    print(f"Figure font: {family}")
    return family


def write(path, records, mode="w"):
    records = list(records)
    header = mode != "a" or not path.exists()
    with path.open(mode, newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        if header:
            writer.writeheader()
        writer.writerows(records)
