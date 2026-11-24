"""Compare our unified Kev-0.8B SOTA checkpoint against Official Kev-0.8B v1.0 across all development and locked test
suites, computing 2,000-resample record-clustered paired bootstrap 95% CIs wherever reference rows.json exist."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kev.metrics import metrics, paired_bootstrap, served_at, unknowable_report  # noqa: E402
from kev.rounds import served_clean  # noqa: E402
from kev.suite import read_json  # noqa: E402

DROP_IDS = {"codereviewer/cls-test/13657", "codereviewer/cls-test/19245"}
BREADTH_EXCLUDE = {"routerbench", "cfcolor", "humicroedit", "chessbench"}

# Official Kev-0.8B v1.0 (Round 15 / Round 28 pool T=2.35) reference reads in runs/
OFFICIAL_REFS = {
    "v7-dev": ("runs/r15-08b/00-trial-0/development", 2.35),
    "tv4-dev": ("runs/r15-08b/00-trial-0/transfer", 2.35),
    "tv4-test": ("runs/locked/kev-08b-r15-ungated/transfer", 2.35),
    "breadth-dev": ("runs/fam-08b-breadth", 2.35),
    "tv9-dev": ("runs/r15-08b-a-v9", 2.35),
    "hard-dev": ("runs/r15-08b-a-hard", 2.35),
    "devtools-dev": ("runs/r15-08b-a-devtools", 2.35),
    "docs-dev": ("runs/r15-08b-a-docs", 2.35),
    "longdoc-dev": ("runs/r28-08b-r15-longdoc", 2.35),
}

OFFICIAL_TEST_REPORTS = {
    "v7-test": ("runs/locked/kev-08b-r15-ungated/summary.json", "decision"),
    "breadth-test": ("runs/fam-08b-breadthtest/report.json", "clean"),
    "devtools-test (vs r15c)": ("runs/r15c-08b-cand-devtest/report.json", "clean"),
    "r3-test": ("runs/r15-08b-a-r3test/report.json", "clean"),
}

CAND_ONLY_TESTS = ["tv9-test", "hard-test", "docs-test", "longdoc-test"]


def load_served_rows(dir_path: Path, temp_override=None):
    rows_file = dir_path / "rows.json"
    if not rows_file.exists():
        return None
    raw_rows = [r for r in read_json(rows_file) if r["id"] not in DROP_IDS]
    if temp_override is not None:
        return served_at(raw_rows, temp_override)
    # Candidate rows already served at head.pt shipped temperature
    return [r for r in raw_rows if r["variant"] == "clean" and r["source"] != "unknowable"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand_prefix", default="runs/sota", help="prefix such that <cand_prefix>-<suite> holds candidate benchmark output")
    ap.add_argument("--self_check", action="store_true", help="verify Official Kev-0.8B v1.0 reference rows/reports load cleanly")
    a = ap.parse_args()

    print("| Suite | Split | Official Acc | Official Brier | Official ECE | SOTA Acc | SOTA Brier | SOTA ECE | Paired Acc Delta [95% CI] |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---|")

    for key, (ref_rel, ref_t) in OFFICIAL_REFS.items():
        ref_dir = ROOT / ref_rel
        ref_rows = load_served_rows(ref_dir, temp_override=ref_t)
        if ref_rows is None:
            continue
        if key == "breadth-dev":
            ref_aud = [r for r in ref_rows if r["source"] not in BREADTH_EXCLUDE]
        ref_m = metrics(ref_rows)
        if a.self_check:
            print(f"| {key} | ref-check | {ref_m['acc']:.4f} | {ref_m['brier']:.4f} | {ref_m['ece']:.4f} | - | - | - | n={len(ref_rows)} |")
            if key == "breadth-dev":
                am = metrics(ref_aud)
                print(f"| breadth-dev (audited) | ref-check | {am['acc']:.4f} | {am['brier']:.4f} | {am['ece']:.4f} | - | - | - | n={len(ref_aud)} |")
            continue

        cand_dir = ROOT / f"{a.cand_prefix}-{key}"
        cand_rows = load_served_rows(cand_dir, temp_override=None)
        if cand_rows is None:
            continue
        cand_m = metrics(cand_rows)
        boot = paired_bootstrap(cand_rows, ref_rows, samples=2000, seed=0, metric="acc", aggregation="micro")
        d_acc = boot["micro_acc_delta"]
        lo, hi = boot["ci95"]
        sp = "test" if key.endswith("-test") else "dev"
        print(f"| {key} | {sp} | {ref_m['acc']:.4f} | {ref_m['brier']:.4f} | {ref_m['ece']:.4f} | "
              f"**{cand_m['acc']:.4f}** | **{cand_m['brier']:.4f}** | **{cand_m['ece']:.4f}** | "
              f"`{d_acc:+.4f}` [`{lo:+.4f}`, `{hi:+.4f}`] |")
        if key == "breadth-dev":
            cand_aud = [r for r in cand_rows if r["source"] not in BREADTH_EXCLUDE]
            am_ref, am_cand = metrics(ref_aud), metrics(cand_aud)
            ab = paired_bootstrap(cand_aud, ref_aud, samples=2000, seed=0, metric="acc", aggregation="micro")
            print(f"| breadth-dev (audited) | dev | {am_ref['acc']:.4f} | {am_ref['brier']:.4f} | {am_ref['ece']:.4f} | "
                  f"**{am_cand['acc']:.4f}** | **{am_cand['brier']:.4f}** | **{am_cand['ece']:.4f}** | "
                  f"`{ab['micro_acc_delta']:+.4f}` [`{ab['ci95'][0]:+.4f}`, `{ab['ci95'][1]:+.4f}`] |")

    for label, (rep_rel, subkey) in OFFICIAL_TEST_REPORTS.items():
        rep_path = ROOT / rep_rel
        if not rep_path.exists():
            continue
        rep_data = json.loads(rep_path.read_text())
        ref_m = rep_data["suites"][subkey]["clean"] if subkey != "clean" else rep_data["clean"]
        if a.self_check:
            print(f"| {label} | ref-test | {ref_m['acc']:.4f} | {ref_m['brier']:.4f} | {ref_m['ece']:.4f} | - | - | - | n={ref_m['n']} |")
            continue
        cand_key = label.split(" ")[0]
        cand_rep_path = ROOT / f"{a.cand_prefix}-{cand_key}" / "report.json"
        if not cand_rep_path.exists():
            continue
        cand_m = json.loads(cand_rep_path.read_text())["clean"]
        d_acc = cand_m["acc"] - ref_m["acc"]
        print(f"| {label} | test | {ref_m['acc']:.4f} | {ref_m['brier']:.4f} | {ref_m['ece']:.4f} | "
              f"**{cand_m['acc']:.4f}** | **{cand_m['brier']:.4f}** | **{cand_m['ece']:.4f}** | "
              f"`{d_acc:+.4f}` (report-only ref) |")

    if not a.self_check:
        for cand_key in CAND_ONLY_TESTS:
            cand_rep_path = ROOT / f"{a.cand_prefix}-{cand_key}" / "report.json"
            if not cand_rep_path.exists():
                continue
            cand_m = json.loads(cand_rep_path.read_text())["clean"]
            print(f"| {cand_key} | test | — | — | — | "
                  f"**{cand_m['acc']:.4f}** | **{cand_m['brier']:.4f}** | **{cand_m['ece']:.4f}** | "
                  f"n={cand_m['n']} (new locked test) |")


if __name__ == "__main__":
    main()
