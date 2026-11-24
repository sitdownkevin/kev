"""Compare our Kev-4B SOTA checkpoint against Official Kev-4B v1.0 (jaredpalmer/kev-4b@139fdd94, T=2.4061) across all
development and locked test suites, computing 2,000-resample record-clustered paired bootstrap 95% CIs wherever
reference rows.json exist."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kev.metrics import metrics, paired_bootstrap, served_at  # noqa: E402
from kev.suite import read_json  # noqa: E402

DROP_IDS = {"codereviewer/cls-test/13657", "codereviewer/cls-test/19245"}
BREADTH_EXCLUDE = {"routerbench", "cfcolor", "humicroedit", "chessbench"}
OFF_4B_T = 2.406050072164233

# Official Kev-4B v1.0 (Round 10 skills + Round 28 longdoc/breadth, T=2.4061) reference rows.json in runs/
OFFICIAL_4B_REFS = {
    "v7-dev": ("runs/r10-skills/00-trial-0/development", OFF_4B_T),
    "tv4-dev": ("runs/r10-skills/00-trial-0/transfer", OFF_4B_T),
    "breadth-dev": ("runs/fam-4b-breadth", OFF_4B_T),
    "tv9-dev": ("runs/r10-4b-skills-v9", OFF_4B_T),
    "hard-dev": ("runs/r10-4b-skills-hard", OFF_4B_T),
    "devtools-dev": ("runs/r10-4b-skills-devtools", OFF_4B_T),
    "docs-dev": ("runs/r10-4b-skills-docs", OFF_4B_T),
    "longdoc-dev": ("runs/r28-4b-r10-longdoc", OFF_4B_T),
}

# Official Kev-4B v1.0 locked test reports
OFFICIAL_4B_TEST_REPORTS = {
    "tv4-test": ("runs/locked/kev-4b-r10-ungated/summary.json", "suites.transfer.clean"),
    "v7-test": ("runs/locked/kev-4b-r10-ungated/summary.json", "suites.decision.clean"),
    "breadth-test": ("runs/fam-4b-breadthtest/report.json", "clean"),
    "hard-test": ("runs/release/kev-4b-r10.json", "candidate.hard_test"),
    "devtools-test": ("runs/release/kev-4b-r10.json", "candidate.devtools_test"),
    "docs-test": ("runs/fam-4b-docs1test/report.json", "clean"),
}

CAND_ONLY_TESTS = ["tv9-test", "r3-test", "longdoc-test"]


def get_nested(d: dict, dotted: str) -> dict:
    cur = d
    for k in dotted.split("."):
        cur = cur[k]
    return cur


def load_served_rows(dir_path: Path, temp_override=None):
    rows_file = dir_path / "rows.json"
    if not rows_file.exists():
        return None
    raw_rows = [r for r in read_json(rows_file) if r["id"] not in DROP_IDS]
    if temp_override is not None:
        return served_at(raw_rows, temp_override)
    return [r for r in raw_rows if r["variant"] == "clean" and r["source"] != "unknowable"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand_prefix", default="runs/sota4b", help="prefix such that <cand_prefix>-<suite> holds candidate benchmark output")
    ap.add_argument("--self_check", action="store_true", help="verify Official Kev-4B v1.0 reference rows/reports load cleanly")
    a = ap.parse_args()

    print("| Suite | Split | Official 4B Acc | Official 4B Brier | Official 4B ECE | SOTA 4B Acc | SOTA 4B Brier | SOTA 4B ECE | Paired Acc Delta [95% CI] |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---|")

    for key, (ref_rel, ref_t) in OFFICIAL_4B_REFS.items():
        ref_dir = ROOT / ref_rel
        ref_rows = load_served_rows(ref_dir, temp_override=ref_t)
        if ref_rows is None:
            continue
        if key == "breadth-dev":
            ref_aud = [r for r in ref_rows if r["source"] not in BREADTH_EXCLUDE]
        ref_m = metrics(ref_rows)
        if a.self_check:
            print(f"| {key} | ref-dev | {ref_m['acc']:.4f} | {ref_m['brier']:.4f} | {ref_m['ece']:.4f} | - | - | - | n={len(ref_rows)} |")
            if key == "breadth-dev":
                am = metrics(ref_aud)
                print(f"| breadth-dev (audited) | ref-dev | {am['acc']:.4f} | {am['brier']:.4f} | {am['ece']:.4f} | - | - | - | n={len(ref_aud)} |")
            continue

        cand_dir = ROOT / f"{a.cand_prefix}-{key}"
        cand_rows = load_served_rows(cand_dir, temp_override=None)
        if cand_rows is None:
            continue
        cand_m = metrics(cand_rows)
        boot = paired_bootstrap(cand_rows, ref_rows, samples=2000, seed=0, metric="acc", aggregation="micro")
        d_acc = boot["micro_acc_delta"]
        lo, hi = boot["ci95"]
        print(f"| {key} | dev | {ref_m['acc']:.4f} | {ref_m['brier']:.4f} | {ref_m['ece']:.4f} | "
              f"**{cand_m['acc']:.4f}** | **{cand_m['brier']:.4f}** | **{cand_m['ece']:.4f}** | "
              f"`{d_acc:+.4f}` [`{lo:+.4f}`, `{hi:+.4f}`] |")
        if key == "breadth-dev":
            cand_aud = [r for r in cand_rows if r["source"] not in BREADTH_EXCLUDE]
            am_ref, am_cand = metrics(ref_aud), metrics(cand_aud)
            ab = paired_bootstrap(cand_aud, ref_aud, samples=2000, seed=0, metric="acc", aggregation="micro")
            print(f"| breadth-dev (audited) | dev | {am_ref['acc']:.4f} | {am_ref['brier']:.4f} | {am_ref['ece']:.4f} | "
                  f"**{am_cand['acc']:.4f}** | **{am_cand['brier']:.4f}** | **{am_cand['ece']:.4f}** | "
                  f"`{ab['micro_acc_delta']:+.4f}` [`{ab['ci95'][0]:+.4f}`, `{ab['ci95'][1]:+.4f}`] |")

    for key, (rep_rel, dotted) in OFFICIAL_4B_TEST_REPORTS.items():
        rep_path = ROOT / rep_rel
        if not rep_path.exists():
            continue
        ref_m = get_nested(json.loads(rep_path.read_text()), dotted)
        if a.self_check:
            print(f"| {key} | ref-test | {ref_m['acc']:.4f} | {ref_m['brier']:.4f} | {ref_m['ece']:.4f} | - | - | - | n={ref_m['n']} |")
            continue
        cand_rep_path = ROOT / f"{a.cand_prefix}-{key}" / "report.json"
        if not cand_rep_path.exists():
            continue
        cand_rows = load_served_rows(ROOT / f"{a.cand_prefix}-{key}", temp_override=None)
        cand_m = metrics(cand_rows) if cand_rows is not None else json.loads(cand_rep_path.read_text())["clean"]
        d_acc = cand_m["acc"] - ref_m["acc"]
        print(f"| {key} | test | {ref_m['acc']:.4f} | {ref_m['brier']:.4f} | {ref_m['ece']:.4f} | "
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
                  f"n={cand_m['n']} |")


if __name__ == "__main__":
    main()
