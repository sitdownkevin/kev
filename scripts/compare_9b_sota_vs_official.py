"""Compare our Kev-9B SOTA checkpoint against Official Kev-9B v2 (Kev 1.0, jaredpalmer/kev-9b@b5d8c18e, T=2.1936) across
all development and locked test suites, computing 2,000-resample record-clustered paired bootstrap 95% CIs wherever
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
OFF_9B_T = 2.193649959389252

# Official Kev-9B v2 (Round 18 joint + Round 27 confirmation + Round 29 longdoc, T=2.1936) reference rows.json in runs/
OFFICIAL_9B_DEV_REFS = {
    "tv4-dev": ("runs/r18-9b/00-trial-0/transfer", OFF_9B_T),
    "breadth-dev": ("runs/fam-9bnew-breadth", OFF_9B_T),
    "tv9-dev": ("runs/r18-9b-joint-lr2e5-v9", OFF_9B_T),
    "hard-dev": ("runs/r18-9b-joint-lr2e5-hard", OFF_9B_T),
    "devtools-dev": ("runs/r18-9b-joint-lr2e5-devtools", OFF_9B_T),
    "docs-dev": ("runs/r18-9b-joint-lr2e5-docs", OFF_9B_T),
    "longdoc-dev": ("runs/r29-9b-r18a-longdoc", OFF_9B_T),
}

# Report-only dev reference for v7-dev (from kev-9b.md / runs/r18-9b/00-trial-0/result.json rescaled or Model Card 0.874)
OFFICIAL_9B_V7_DEV = {"n": 1264, "acc": 0.8742088607594937}

# Official Kev-9B v2 locked test rows.json (exact paired bootstrap available!)
OFFICIAL_9B_TEST_ROW_REFS = {
    "tv4-test": ("runs/locked/kev-9b-r27-ungated/transfer", OFF_9B_T),
    "hard-test": ("runs/r27c-9b-cand-hardtest", OFF_9B_T),
    "devtools-test": ("runs/r27c-9b-cand-devtest", OFF_9B_T),
    "docs-test": ("runs/r27c-9b-cand-docs1test", OFF_9B_T),
    "r3-test": ("runs/r18-9b-joint-lr2e5-r3test", OFF_9B_T),
}

# Official Kev-9B v2 locked test report-only references (runs/release/kev-9b-r27.json)
OFFICIAL_9B_TEST_REPORTS = {
    "v7-test": ("runs/release/kev-9b-r27.json", "candidate.locked_decision"),
    "breadth-test": ("runs/release/kev-9b-r27.json", "candidate.breadth_test"),
}

CAND_ONLY_TESTS = ["tv9-test", "longdoc-test"]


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
    ap.add_argument("--cand_prefix", default="runs/sota9b", help="prefix such that <cand_prefix>-<suite> holds candidate benchmark output")
    ap.add_argument("--self_check", action="store_true", help="verify Official Kev-9B v2 reference rows/reports load cleanly")
    a = ap.parse_args()

    print("| Suite | Split | Official 9B Acc | Official 9B Brier | Official 9B ECE | SOTA 9B Acc | SOTA 9B Brier | SOTA 9B ECE | Paired Acc Delta [95% CI] |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---|")

    # v7-dev (Model Card / result.json clean acc; uncalibrated result.json has raw logits summary only)
    r18_clean = json.loads((ROOT / "runs/r18-9b/00-trial-0/result.json").read_text())["clean"]
    if a.self_check:
        print(f"| v7-dev | ref-dev | {r18_clean['acc']:.4f} | - | - | - | - | - | n={r18_clean['n']} |")
    else:
        cand_rows = load_served_rows(ROOT / f"{a.cand_prefix}-v7-dev", temp_override=None)
        if cand_rows is not None:
            cm = metrics(cand_rows)
            print(f"| v7-dev | dev | {r18_clean['acc']:.4f} | — | — | **{cm['acc']:.4f}** | **{cm['brier']:.4f}** | **{cm['ece']:.4f}** | `{cm['acc'] - r18_clean['acc']:+.4f}` (report-only ref) |")

    for key, (ref_rel, ref_t) in OFFICIAL_9B_DEV_REFS.items():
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

        cand_rows = load_served_rows(ROOT / f"{a.cand_prefix}-{key}", temp_override=None)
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

    for key, (ref_rel, ref_t) in OFFICIAL_9B_TEST_ROW_REFS.items():
        ref_rows = load_served_rows(ROOT / ref_rel, temp_override=ref_t)
        if ref_rows is None:
            continue
        ref_m = metrics(ref_rows)
        if a.self_check:
            print(f"| {key} | ref-test | {ref_m['acc']:.4f} | {ref_m['brier']:.4f} | {ref_m['ece']:.4f} | - | - | - | n={len(ref_rows)} |")
            continue
        cand_rows = load_served_rows(ROOT / f"{a.cand_prefix}-{key}", temp_override=None)
        if cand_rows is None:
            continue
        cand_m = metrics(cand_rows)
        boot = paired_bootstrap(cand_rows, ref_rows, samples=2000, seed=0, metric="acc", aggregation="micro")
        lo, hi = boot["ci95"]
        print(f"| {key} | test | {ref_m['acc']:.4f} | {ref_m['brier']:.4f} | {ref_m['ece']:.4f} | "
              f"**{cand_m['acc']:.4f}** | **{cand_m['brier']:.4f}** | **{cand_m['ece']:.4f}** | "
              f"`{boot['micro_acc_delta']:+.4f}` [`{lo:+.4f}`, `{hi:+.4f}`] |")

    for key, (rep_rel, dotted) in OFFICIAL_9B_TEST_REPORTS.items():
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
