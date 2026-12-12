"""LaTeX tables for the final report, built from the result files in reports/ (and runs/wavelet).

Nothing is trained or rescored: values are copied from the existing JSON and Markdown tables, so the
report cannot drift from them. Output: reports/final_report/tables/*.tex, plus
reports/wavelet_results.md, which summarises the wavelet runs that had no table of their own.

Usage: python scripts/make_report_tables.py
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
OUT = REPORTS / "final_report" / "tables"

TASK_NAMES = {"all": "All statements", "diagnostic": "Diagnostic", "subdiagnostic": "Subdiagnostic",
              "superdiagnostic": "Superdiagnostic", "form": "Form", "rhythm": "Rhythm"}
TASKS = list(TASK_NAMES)

# Wavelet + NN on the official leaderboard (README of helme/ecg_ptbxl_benchmarking): value and the
# largest deviation of the published interval, in thousandths.
WAVELET_PAPER = {"all": (0.849, 0.013), "diagnostic": (0.855, 0.015), "subdiagnostic": (0.859, 0.016),
                 "superdiagnostic": (0.874, 0.007), "form": (0.757, 0.029), "rhythm": (0.890, 0.024)}


# ---------------------------------------------------------------- Markdown tables

def cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def md_tables(path):
    """Every pipe table in a Markdown file as (heading, header, rows); repeated header names get a suffix."""
    lines = Path(path).read_text().splitlines()
    tables, heading, i = [], "", 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("#"):
            heading = line.lstrip("#").strip()
        if line.startswith("|") and i + 1 < len(lines) and set(lines[i + 1].replace("|", "").strip()) <= set("-: "):
            header, seen = [], {}
            for name in cells(line):
                seen[name] = seen.get(name, 0) + 1
                header.append(name if seen[name] == 1 else f"{name} {seen[name]}")
            rows, i = [], i + 2
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(dict(zip(header, cells(lines[i]))))
                i += 1
            tables.append((heading, header, rows))
            continue
        i += 1
    return tables


def md_table(path, first_columns, heading=None):
    for h, header, rows in md_tables(path):
        if header[:len(first_columns)] == list(first_columns) and (heading is None or h.startswith(heading)):
            return rows
    raise KeyError(f"{path}: no table starting with {first_columns} under {heading}")


# ---------------------------------------------------------------- formatting

def tex(s):
    """Escape text and typeset signed numbers and intervals: '-0.015 (-0.024 to -0.006)' -> '$-0.015$ [$-0.024$, $-0.006$]'."""
    s = str(s).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")
    s = re.sub(r"\(([+-]?\d[\d.]*) to ([+-]?\d[\d.]*)\)", r"[\1, \2]", s)
    s = re.sub(r"(?<![\w.$])([+-])(\d[\d.]*)", r"$\1\2$", s)
    return s


def signed(x, digits=3):
    return f"{x:+.{digits}f}"


def diff_ci(d, digits=3):
    return tex(f"{signed(d['diff'], digits)} ({signed(d['ci95'][0], digits)} to {signed(d['ci95'][1], digits)})")


def write(name, colspec, header, body, size=r"\small", sep=None):
    lines = [size] + ([rf"\setlength{{\tabcolsep}}{{{sep}}}"] if sep else [])
    lines += [rf"\begin{{tabular}}{{{colspec}}}", r"\toprule", *header, r"\midrule"]
    for row in body:
        lines.append(row if isinstance(row, str) else " & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- tables

def wavelet_means():
    """Means over the three seeds; without runs/ (not in git), read back the summary written earlier."""
    if not (ROOT / "runs/wavelet/db6").exists():
        rows = md_table(REPORTS / "wavelet_results.md", ["Task", "Paper"])
        return {r["Task"]: float(r["Ours, mean of seeds"]) for r in rows}
    means = {}
    for task in TASKS:
        aucs = [json.loads(p.read_text())["macro_auc_test"]
                for p in sorted((ROOT / "runs/wavelet/db6" / task).glob("seed*/metrics.json"))]
        assert len(aucs) == 3, (task, len(aucs))
        means[task] = (sum(aucs) / len(aucs), aucs)
    lines = ["# Wavelet + NN baseline", "",
             "db6 as in the official code, 3 seeds, fold 10 macro-AUC (runs/wavelet/db6). Paper values from the",
             "official leaderboard, with the largest deviation of the published interval.", "",
             "| Task | Paper | Ours, mean of seeds | Seeds | Inside paper's interval |", "| --- | --- | --- | --- | --- |"]
    for task in TASKS:
        mean, aucs = means[task]
        paper, pm = WAVELET_PAPER[task]
        inside = "yes" if abs(round(mean, 3) - paper) <= pm + 1e-9 else "no"
        lines.append(f"| {task} | {paper:.3f} ± {pm:.3f} | {mean:.6f} | {', '.join(f'{a:.6f}' for a in aucs)} | {inside} |")
    (REPORTS / "wavelet_results.md").write_text("\n".join(lines) + "\n")
    return {t: m for t, (m, _) in means.items()}


def table_repro():
    rows = json.loads((REPORTS / "repro_results.json").read_text())["rows"]
    by = {(r["task"], r["model"]): r for r in rows}
    wav = wavelet_means()
    body = []
    for task in TASKS:
        x = by[(task, "xresnet1d101")]
        row = [TASK_NAMES[task], str(x["n_labels"]), f"{x['n_test']:,}"]
        for model in ("xresnet1d101", "inception1d"):
            r = by[(task, model)]
            row += [rf"{r['paper']:.3f}\,$\pm$\,{r['paper_pm']:.3f}",
                    f"{r['mean']:.3f}" + ("" if r["inside_paper_interval"] else r"$^{\dagger}$")]
        paper, pm = WAVELET_PAPER[task]
        inside = abs(round(wav[task], 3) - paper) <= pm + 1e-9
        row += [rf"{paper:.3f}\,$\pm$\,{pm:.3f}", f"{wav[task]:.3f}" + ("" if inside else r"$^{\dagger}$")]
        body.append(row)
    header = [r" & & & \multicolumn{2}{c}{xresnet1d101} & \multicolumn{2}{c}{inception1d} & \multicolumn{2}{c}{Wavelet + NN} \\",
              r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
              r"Task & Labels & Test records & Paper & Ours & Paper & Ours & Paper & Ours \\"]
    write("repro", "lrrcccccc", header, body, sep="4pt")


def table_rf_summary():
    rows = md_table(REPORTS / "reproduction_notes.md", ["Setting", "Fold"])
    body = [[tex(r["Setting"]), r["Fold"], r["Mean absolute gap"], r["Cells within 0.01"].replace("/", " of ")] for r in rows]
    header = [r"Tree depth & Fold & Mean absolute gap to Table 2 & Cells within 0.01 \\"]
    write("rf_summary", "llcc", header, body)


def table_main():
    best = {r["task"]: r for r in json.loads((REPORTS / "feature_models.json").read_text())["best"]}
    body = []
    for task in TASKS:
        r = best[task]
        assert r["features"] == "All three" and r["model"] == "xgb"
        body.append([TASK_NAMES[task], f"{r['n_test']:,}", f"{r['fold10']:.3f}", f"{r['xresnet1d101']['auc']:.3f}",
                     diff_ci(r["xresnet1d101"]), f"{r['inception1d']['auc']:.3f}", diff_ci(r["inception1d"])])
    header = [r" & & XGBoost & \multicolumn{2}{c}{xresnet1d101} & \multicolumn{2}{c}{inception1d} \\",
              r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
              r"Task & Test records & all three sets & AUC & Minus XGBoost [95\% CI] & AUC & Minus XGBoost [95\% CI] \\"]
    write("main", "lrccccc", header, body, size=r"\footnotesize", sep="4pt")


def table_counts():
    rows = md_table(REPORTS / "extension_notes.md", ["Model", "Feature sets"])
    body = [[r["Model"], tex(r["Feature sets"]), r["Features win"], r["Tie"], r["CNN wins"]] for r in rows]
    header = [r"Feature model & Feature sets & Features better & Tie & xresnet1d101 better \\"]
    write("counts", "llccc", header, body)


def table_leads():
    d = json.loads((REPORTS / "reduced_leads.json").read_text())
    body = []
    for r in d["tasks"]:
        body.append([TASK_NAMES[r["task"]], f"{r['12 leads']:.3f}", f"{r['limb']['auc']:.3f}", diff_ci(r["limb"]["loss"]),
                     f"{r['I']['auc']:.3f}", diff_ci(r["I"]["loss"])])
    body.append(r"\midrule")
    body.append(r"\multicolumn{6}{l}{\emph{Statement categories of the all-statements model}} \\")
    for r in d["categories"]:
        body.append([f"{r['category'].capitalize()} ({r['labels']})", f"{r['12']:.3f}", f"{r['limb']:.3f}",
                     diff_ci(r["loss_limb"]), f"{r['I']:.3f}", diff_ci(r["loss_I"])])
    header = [r" & & \multicolumn{2}{c}{Six limb leads} & \multicolumn{2}{c}{Lead I} \\",
              r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
              r"Task & 12 leads & AUC & Loss [95\% CI] & AUC & Loss [95\% CI] \\"]
    write("leads", "lccccc", header, body)


def table_subgroups():
    groups = md_table(REPORTS / "subgroups.md", ["Variable", "Group", "Records"])
    gaps = md_table(REPORTS / "subgroups.md", ["Variable", "Group", "Reference", "Model"])
    gap = {(g["Variable"], g["Group"], g["Model"]): g for g in gaps}
    refs = {(g["Variable"], g["Group"]): g["Reference"] for g in gaps}
    body, last = [], None
    for r in groups:
        var, grp = r["Variable"], r["Group"]
        first = var != last
        if last is not None and first:
            body.append(r"\addlinespace")
        last = var
        cnn_auc, feat_auc = r["CNN (95% CI)"].split(" ")[0], r["Features (95% CI)"].split(" ")[0]
        if (var, grp, "cnn") in gap:
            g_cnn = tex(f"{gap[(var, grp, 'cnn')]['Gap']} ({gap[(var, grp, 'cnn')]['95% CI']})")
            g_feat = tex(f"{gap[(var, grp, 'features')]['Gap']} ({gap[(var, grp, 'features')]['95% CI']})")
        else:
            g_cnn = g_feat = "reference"
        body.append([var.capitalize() if first else "", tex(grp).replace("40-59", "40--59").replace("60-74", "60--74"), f"{int(r['Records']):,}", cnn_auc, feat_auc,
                     g_cnn, g_feat])
    header = [r" & & & \multicolumn{2}{c}{Macro-AUC} & \multicolumn{2}{c}{Gap to reference group [95\% CI]} \\",
              r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
              r"Variable & Group & Records & CNN & XGBoost & CNN & XGBoost \\"]
    write("subgroups", "llrcccc", header, body, size=r"\footnotesize", sep="4pt")


def table_label_counts():
    rows = md_table(REPORTS / "extension_notes.md", ["xresnet1d101 input"])
    names = {"500 Hz, paper setting": "500 Hz, appendix setting", "100 Hz": "100 Hz, 2.5-s windows (reproduction)",
             "500 Hz": "500 Hz, 2.5-s windows", "5-s windows": "100 Hz, 5-s windows", "10-s windows": "100 Hz, 10-s windows"}
    body = [[names.get(r["xresnet1d101 input"], r["xresnet1d101 input"]), r["Features better"], r["Tie"], r["CNN better"]]
            for r in rows]
    header = [r"xresnet1d101 input & Features better & Tie & CNN better \\"]
    write("label_counts", "lccc", header, body)


def table_sinus():
    rows = md_table(REPORTS / "extension_notes.md", ["Label", "Positives"])
    body = []
    for r in rows:
        cols = []
        for key in ("2.5-s windows", "5-s windows", "10-s windows"):
            value, outcome = re.match(r"(\S+) \((\w+)\)", r[key]).groups()
            cols.append(tex(value) + ("" if outcome == "tie" else r"$^{*}$"))
        body.append([tex(r["Label"]), r["Positives"], *cols])
    header = [r"Label & Positives & 2.5-s windows & 5-s windows & 10-s windows \\"]
    write("sinus", "lcccc", header, body)


def table_fusion():
    rows = [r for r in md_table(REPORTS / "late_fusion.md", ["Task", "CNN input"]) if r["CNN input"] == "100 Hz"]
    body = [[TASK_NAMES[r["Task"]], r["w (CNN)"], r["CNN"], r["XGBoost"], r["Fused"], tex(r["Fused minus XGBoost"]),
             tex(r["Fused minus CNN"])] for r in rows]
    header = [r"Task & $w$ & CNN & XGBoost & Average & Minus XGBoost [95\% CI] & Minus CNN [95\% CI] \\"]
    write("fusion", "lcccccc", header, body, sep="5pt")


def table_rf_cells():
    rows = md_table(REPORTS / "rf_results.md", ["Feature set", "Task"])
    sets = {"unig": "Uni-G", "12sl": "12SL", "ecgdeli": "ECGDeli"}
    body = [[sets[r["Feature set"]], TASK_NAMES[r["Task"]], r["Table 2"], r["Fold 10 (val_auc in the code)"],
             r["Fold 9 (test_auc in the code)"]] for r in rows]
    header = [r"Feature set & Task & PTB-XL+ Table 2 & Fold 10 (``val\_auc'') & Fold 9 (``test\_auc'') \\"]
    write("rf_cells", "llccc", header, body)


def table_variants_auc():
    rows = md_table(REPORTS / "variants.md", ["Task", "Features", "xresnet1d101"])
    cols = ["Features", "xresnet1d101", "5-s windows", "10-s windows", "500 Hz", "500 Hz, paper setting", "Transformer",
            "Fusion", "Late fusion"]
    names = {"all": "All statements", "all: diagnostic statements": r"\quad diagnostic part",
             "all: form statements": r"\quad form part", "all: rhythm statements": r"\quad rhythm part"}
    body = [[names.get(r["Task"], TASK_NAMES.get(r["Task"], r["Task"])), *[r[c] for c in cols]] for r in rows]
    header = [r"Task & XGBoost & xresnet1d101 & 5-s & 10-s & 500 Hz & Appendix & Transformer & Features & Late \\",
              r" & all three & (reproduction) & windows & windows & & setting & & in head & fusion \\"]
    write("variants_auc", "lccccccccc", header, body, size=r"\footnotesize", sep="3.5pt")


def table_curves():
    heads = [("superdiagnostic classes", "Superdiag."), ("all statements", "All"), ("diagnostic statements", "Diagnostic"),
             ("form statements", "Form"), ("rhythm statements", "Rhythm")]
    tables = {h: md_table(REPORTS / "learning_curves.md", ["Patients", "Records"], heading=h) for h, _ in heads}
    body = []
    for i, size in enumerate(r["Patients"] for r in tables["superdiagnostic classes"]):
        row = [tex(size)]
        for h, _ in heads:
            r = tables[h][i]
            assert r["Patients"] == size
            value = r["CNN - XGBoost (95% CI)"].split(" ")[0]
            winner = r["Winner"]
            cell = tex(value)
            if winner == "features":
                cell = r"{\boldmath" + cell + "}"
            elif winner == "CNN":
                cell = r"\underline{" + cell + "}"
            row.append(cell)
        body.append(row)
    header = [r"Patients & " + " & ".join(n for _, n in heads) + r" \\"]
    write("curves", "lccccc", header, body)


def table_changes():
    rows = md_table(REPORTS / "extension_notes.md", ["Proposal", "What ran"])
    lines = [r"\footnotesize", r"\begin{tabularx}{\textwidth}{>{\raggedright\arraybackslash}p{0.22\textwidth}"
             r">{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X}", r"\toprule",
             r"Proposal & What ran & Effect \\", r"\midrule"]
    lines += [" & ".join(tex(r[k]) for k in ("Proposal", "What ran", "Effect")) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabularx}"]
    (OUT / "changes.tex").write_text("\n".join(lines) + "\n")


def rf_seed_means():
    """Released Random Forest code run unchanged: fold 10 and fold 9 macro-AUC per cell, mean of five seeds.

    Summarised from runs/rf_repro into reports/rf_seed_means.md, which stands in when runs/ (not in git) is absent.
    """
    path = REPORTS / "rf_seed_means.md"
    runs = ROOT / "runs/rf_repro"
    if not runs.exists():
        return {(r["Feature set"], r["Task"]): (float(r["Fold 10"]), float(r["Fold 9"]))
                for r in md_table(path, ["Feature set", "Task"])}
    names = {"label_all": "all", "label_diag": "diagnostic", "label_diag_subclass": "subdiagnostic",
             "label_diag_superclass": "superdiagnostic", "label_form": "form", "label_rhythm": "rhythm"}
    cells = {}
    for f in sorted(runs.glob("*_seed*.json")):
        d = json.loads(f.read_text())
        cells.setdefault((d["dataset"], names[d["label_class"]]), []).append(d)
    table2 = {(r["dataset"], r["task"]): r["table2"] for r in json.loads((REPORTS / "rf_results.json").read_text())}
    out = {}
    lines = ["# Released Random Forest code, mean of five seeds", "",
             "PTB-XL+ benchmark code run unchanged (default depth), seeds 0-4, from runs/rf_repro. Fold 10 is the",
             "documented test fold (the code calls it val_auc); fold 9 is what the code calls test_auc.", "",
             "| Feature set | Task | Table 2 | Fold 10 | Fold 9 |", "| --- | --- | --- | --- | --- |"]
    for ds in ("unig", "12sl", "ecgdeli"):
        for task in TASKS:
            runs_ = cells[(ds, task)]
            assert len(runs_) == 5, (ds, task, len(runs_))
            m10 = sum(r["macro_auc_fold10"] for r in runs_) / 5
            m9 = sum(r["macro_auc_fold9"] for r in runs_) / 5
            out[(ds, task)] = (m10, m9)
            lines.append(f"| {ds} | {task} | {table2[(ds, task)]:.3f} | {m10:.6f} | {m9:.6f} |")
    within = sum(abs(out[k][0] - table2[k]) <= 0.01 for k in out)
    lines += ["", f"Within 0.01 of Table 2 on fold 10: {within} of 18."]
    path.write_text("\n".join(lines) + "\n")
    return out


def table_repro_all():
    """CNNs, wavelet baseline and Random Forests next to the published values."""
    rows = json.loads((REPORTS / "repro_results.json").read_text())["rows"]
    by = {(r["task"], r["model"]): r for r in rows}
    wav, rf = wavelet_means(), rf_seed_means()
    table2 = {(r["dataset"], r["task"]): r["table2"] for r in json.loads((REPORTS / "rf_results.json").read_text())}

    def pm(value, dev):
        return rf"{value:.3f}$\pm${dev:.3f}"

    def mark(text, ok):
        return text + ("" if ok else r"$^{\dagger}$")

    body = []
    for model in ("xresnet1d101", "inception1d"):
        body.append([model, "Paper", *[pm(by[(t, model)]["paper"], by[(t, model)]["paper_pm"]) for t in TASKS]])
        body.append(["", "Ours", *[mark(f"{by[(t, model)]['mean']:.3f}", by[(t, model)]["inside_paper_interval"])
                                   for t in TASKS]])
        body.append(r"\addlinespace")
    body.append(["Wavelet + NN", "Paper", *[pm(*WAVELET_PAPER[t]) for t in TASKS]])
    body.append(["", "Ours", *[mark(f"{wav[t]:.3f}", abs(round(wav[t], 3) - WAVELET_PAPER[t][0]) <= WAVELET_PAPER[t][1] + 1e-9)
                               for t in TASKS]])
    body.append(r"\midrule")
    for ds, name in (("unig", "Uni-G"), ("12sl", "12SL"), ("ecgdeli", "ECGDeli")):
        body.append([f"RF, {name}", "Paper", *[f"{table2[(ds, t)]:.3f}" for t in TASKS]])
        body.append(["", "Ours", *[mark(f"{rf[(ds, t)][0]:.3f}", abs(rf[(ds, t)][0] - table2[(ds, t)]) <= 0.01) for t in TASKS]])
        if ds != "ecgdeli":
            body.append(r"\addlinespace")
    header = [r"Model & Result & All & Diagnostic & Subdiag. & Superdiag. & Form & Rhythm \\",
              r" & & (71) & (44) & (23) & (5) & (19) & (12) \\"]
    write("repro_all", "llcccccc", header, body, sep="3pt")


def table_variant_outcomes():
    rows = md_table(REPORTS / "variants.md", ["Network", "Better than xresnet1d101"])
    names = {"xresnet1d101": "xresnet1d101 (reproduction)", "5-s windows": "5-s windows", "10-s windows": "10-s windows",
             "500 Hz": "500 Hz input", "500 Hz, paper setting": "500 Hz, appendix setting", "Transformer": "Transformer",
             "Fusion": "Features in the CNN head", "Late fusion": "Late fusion with XGBoost",
             "Picked on fold 9": "Best network on fold 9, per task"}
    dash = lambda v: "--" if v == "-" else v  # noqa: E731
    body = [[names[r["Network"]], dash(r["Better than xresnet1d101"]), dash(r["Tie"]), dash(r["Worse"]),
             r["Features win"], r["Tie 2"], r["Network wins"]] for r in rows]
    header = [r" & \multicolumn{3}{c}{Against xresnet1d101} & \multicolumn{3}{c}{Against XGBoost} \\",
              r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
              r"Network & Better & Tie & Worse & Features better & Tie & Network better \\"]
    write("variant_outcomes", "lcccccc", header, body)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for build in (table_repro_all, table_variant_outcomes, table_repro, table_rf_summary, table_main, table_counts, table_leads, table_subgroups,
                  table_label_counts, table_sinus, table_fusion, table_rf_cells, table_variants_auc, table_curves,
                  table_changes):
        build()
    print("wrote", sorted(p.name for p in OUT.glob("*.tex")))
