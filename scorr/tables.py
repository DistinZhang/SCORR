"""Rebuild aggregate scores and check the saved CSVs and optional LaTeX tables."""
from collections import Counter, defaultdict
import math
import re
import statistics
import numpy as np
import data
from scorr import ROOT, MAIN, ABL, VARIANTS, analysis_args, key, rows, new_output, run_folder, write

MANUSCRIPT = ROOT / "els-cas-templates"
GROUPS = [(c, b) for c in data.COSTS for b in ("0.10", "0.05")]


def five_seed_scores(cases, source=None, section=None):
    """Read paired endpoints, keeping seed identity for group and total SDs."""
    runs = defaultdict(lambda: defaultdict(dict))
    initial = {}
    for folder, names in ((MAIN, ("SCORR", "AT-ILS")), (ABL, VARIANTS)):
        if section == MAIN and folder == ABL:
            continue
        for r in rows(run_folder(folder, source)/"results.csv"):
            name, seed = r["method"], int(r["seed"])
            if section == ABL and name == "AT-ILS":
                continue
            if name not in names or float(r["seconds"]) != 600:
                raise ValueError("Tables 2-4 require the 600-second protocol")
            if name != "I":
                digest = r["initial_sequence_sha256"]
                assert digest and initial.setdefault((key(r), seed), digest) == digest
            label = "w/o " + VARIANTS[name] if name in VARIANTS else name
            values = runs[label][key(r)]
            assert seed not in values
            values[seed] = int(r["LCC"])
    if len(runs) != {None:7, MAIN:2, ABL:6}[section]:
        raise ValueError("Missing methods for this table")
    for scores in runs.values():
        if set(scores) != cases or any(set(v) != set(range(5)) for v in scores.values()):
            raise ValueError("Expected 144 instances per method with seeds 0-4")
    return runs


def aggregate_scores(cases, methods, source=None, section=None):
    sizes = {n: int(data.INDEX[n, "unit"]["N"]) for n in data.NETWORKS}
    runs = five_seed_scores(cases, source, section)
    means = {m: {k: statistics.mean(v.values()) for k, v in scores.items()}
             for m, scores in runs.items()}
    main = means["SCORR"]
    if section != ABL:
        methods = {**methods, "AT-ILS": means["AT-ILS"]}
    variants = {m: means[m] for m in means if m.startswith("w/o ")}

    def stats(name, selected):
        totals = [math.fsum(runs[name][k][s] / sizes[k[2]] for k in selected) for s in range(5)]
        return [f"{statistics.mean(totals):.2f}", f"{statistics.stdev(totals):.2f}"]

    result = {MAIN: [], ABL: []}
    for num, groups in enumerate((GROUPS[:2], GROUPS[2:], GROUPS), start=2):
        if section and (num == 4) != (section == ABL):
            continue
        values = variants if num == 4 else methods
        best = {k: min(v[k] for v in values.values() if k in v) for k in main if k[:2] in groups}
        for name, scores in {"SCORR": main, **values}.items():
            if not any(k[:2] in groups for k in scores):
                continue
            for group in groups + [None]:
                selected = [k for k in scores if k[:2] in ([group] if group else groups)]
                total = math.fsum(scores[k] / sizes[k[2]] for k in selected)
                score, sd = stats(name, selected) if name in runs else (f"{total:.2f}", "")
                paired = paired_sd = ""
                if len(selected) < 24 * (1 if group else len(groups)):
                    paired, paired_sd = stats("SCORR", selected)
                wins = ties = losses = ""
                if num != 4 or name != "SCORR":
                    ref = best if name == "SCORR" else scores
                    wtl = Counter(np.sign(main[k] - ref[k]) for k in selected)
                    wins, ties, losses = (str(wtl[s]) for s in (-1, 0, 1))
                cost, ratio = group or ("total", "")
                result[ABL if num == 4 else MAIN].append(dict(
                    table=str(num), method=name, cost=cost, budget_ratio=ratio,
                    instances=str(len(selected)), f_hat=score, sample_sd=sd, wins=wins,
                    ties=ties, losses=losses, paired_scorr=paired, paired_scorr_sd=paired_sd))
    return result


def check_tables(cases, methods):
    scores = aggregate_scores(cases, methods)
    for folder, records in scores.items():
        path = folder/"scores.csv"
        assert rows(path) == records, path
    if not MANUSCRIPT.exists():
        return
    tex = (MANUSCRIPT/"sections/05_experiments.tex").read_text()
    datasets = tex.split(r"\begin{tabular*}", 1)[1].split(r"\bottomrule", 1)[0]
    seen = set()
    for line in datasets.splitlines():
        parts = [s.strip() for s in line.split("&")]
        if len(parts) != 6 or not parts[2].isdigit():
            continue
        name = parts[1].replace(r"\_", "_")
        n, edges = data.topology(name)
        m = len(edges)
        assert (n, m) == (int(parts[2]), int(parts[3])), name
        assert parts[4] == f"{2*m/n:.2f}" and parts[5].split()[0] == f"{2*m/n/(n-1):.5f}", name
        assert name not in seen
        seen.add(name)
    assert seen == set(data.NETWORKS)
    labels = {"EI_s1": r"EI $\sigma_1$", "Domirank": "DomiRank",
              "CritRL_MIX": "CritRL-MIX",
              **{f"CollectiveInfluenceL{i}": rf"CI $\ell={i}$" for i in (1, 2, 3)}}
    sections = tex.split(r"\begin{tabular}")[1:4]
    assert len(sections) == 3
    for num, section in enumerate(sections, start=2):
        table = section.split(r"\midrule", 1)[1].split(r"\bottomrule", 1)[0]
        table = re.sub(r"\\RevCell\{(?:[^{}]|\{[^{}]*\})*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", table)
        assert r"\RevCell" not in table
        cells = {parts[0].strip("{}"): parts[1:] for line in table.splitlines()
                 if len(parts := [p.strip() for p in line.split("&")]) > 1}
        for row in scores[ABL if num == 4 else MAIN]:
            if row["table"] != str(num):
                continue
            label = labels.get(row["method"], row["method"])
            number, outcome = cells[label][:2]
            del cells[label][:2]
            expected = [row[k] for k in ("f_hat", "sample_sd", "paired_scorr", "paired_scorr_sd") if row[k]]
            assert re.findall(r"\d+\.\d+", number) == expected, (label, number, expected)
            assert (r"\pm" in number) == (len(expected) >= 2)
            wtl = "/".join(row[k] for k in ("wins", "ties", "losses")) if row["wins"] else "---"
            assert outcome.removesuffix(r"\\").strip() == wtl, (label, outcome, wtl)
        assert not any(cells.values()), num


if __name__ == "__main__":
    from scorr.report import CASES, scores_by_method
    args = analysis_args(__doc__)
    for folder, records in aggregate_scores(CASES, scores_by_method(args.input), args.input).items():
        path = new_output(folder, "tables", args.output)/"scores.csv"
        write(path, records)
        print(path)
