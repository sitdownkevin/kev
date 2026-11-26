"""Unified multi-scale benchmark comparison of Kev-SOTA (0.8B, 4B, 9B) against Official Kev 1.0 releases.

Computes 2,000-resample record-clustered paired bootstrap 95% CIs wherever official `rows.json` exist, and compares
against locked official `report.json` / release manifests otherwise.

Usage:
    uv run python scripts/compare_sota_vs_official.py --scale all
    uv run python scripts/compare_sota_vs_official.py --scale 9b --cand_prefix runs/sota9b
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kev.metrics import metrics, paired_bootstrap, served_at  # noqa: E402
from kev.suite import read_json  # noqa: E402

DROP_IDS = {"codereviewer/cls-test/13657", "codereviewer/cls-test/19245"}
BREADTH_EXCLUDE = {"routerbench", "cfcolor", "humicroedit", "chessbench"}

SCALE_SPECS = {
    "0.8b": {
        "title": "Kev-0.8B-SOTA vs Official Kev-0.8B v1.0 (T=2.35)",
        "default_prefix": "runs/sota",
        "row_refs": {
            "v7-dev": ("runs/r15-08b/00-trial-0/development", 2.35),
            "tv4-dev": ("runs/r15-08b/00-trial-0/transfer", 2.35),
            "tv4-test": ("runs/locked/kev-08b-r15-ungated/transfer", 2.35),
            "breadth-dev": ("runs/fam-08b-breadth", 2.35),
            "tv9-dev": ("runs/r15-08b-a-v9", 2.35),
            "hard-dev": ("runs/r15-08b-a-hard", 2.35),
            "devtools-dev": ("runs/r15-08b-a-devtools", 2.35),
            "docs-dev": ("runs/r15-08b-a-docs", 2.35),
            "longdoc-dev": ("runs/r28-08b-r15-longdoc", 2.35),
        },
        "report_refs": {
            "v7-test": ("runs/locked/kev-08b-r15-ungated/summary.json", "suites.decision.clean"),
            "breadth-test": ("runs/fam-08b-breadthtest/report.json", "clean"),
            "devtools-test": ("runs/r15c-08b-cand-devtest/report.json", "clean"),
            "r3-test": ("runs/r15-08b-a-r3test/report.json", "clean"),
        },
        "cand_only": ["tv9-test", "hard-test", "docs-test", "longdoc-test"],
    },
    "4b": {
        "title": "Kev-4B-SOTA vs Official Kev-4B v1.0 (T=2.4061)",
        "default_prefix": "runs/sota4b",
        "row_refs": {
            "v7-dev": ("runs/r10-skills/00-trial-0/development", 2.406050072164233),
            "tv4-dev": ("runs/r10-skills/00-trial-0/transfer", 2.406050072164233),
            "breadth-dev": ("runs/fam-4b-breadth", 2.406050072164233),
            "tv9-dev": ("runs/r10-4b-skills-v9", 2.406050072164233),
            "hard-dev": ("runs/r10-4b-skills-hard", 2.406050072164233),
            "devtools-dev": ("runs/r10-4b-skills-devtools", 2.406050072164233),
            "docs-dev": ("runs/r10-4b-skills-docs", 2.406050072164233),
            "longdoc-dev": ("runs/r28-4b-r10-longdoc", 2.406050072164233),
        },
        "report_refs": {
            "tv4-test": ("runs/release/kev-4b-r10.json", "candidate.locked_transfer"),
            "v7-test": ("runs/release/kev-4b-r10.json", "candidate.locked_decision"),
            "breadth-test": ("runs/fam-4b-breadthtest/report.json", "clean"),
            "hard-test": ("runs/release/kev-4b-r10.json", "candidate.hard_test"),
            "devtools-test": ("runs/release/kev-4b-r10.json", "candidate.devtools_test"),
            "docs-test": ("runs/fam-4b-docs1test/report.json", "clean"),
        },
        "cand_only": ["tv9-test", "r3-test", "longdoc-test"],
    },
    "9b": {
        "title": "Kev-9B-SOTA vs Official Kev-9B v2 (T=2.1936)",
        "default_prefix": "runs/sota9b",
        "dev_report_only": {
            "v7-dev": ("runs/r18-9b/00-trial-0/result.json", "clean"),
        },
        "row_refs": {
            "tv4-dev": ("runs/r18-9b/00-trial-0/transfer", 2.193649959389252),
            "breadth-dev": ("runs/fam-9bnew-breadth", 2.193649959389252),
            "tv9-dev": ("runs/r18-9b-joint-lr2e5-v9", 2.193649959389252),
            "hard-dev": ("runs/r18-9b-joint-lr2e5-hard", 2.193649959389252),
            "devtools-dev": ("runs/r18-9b-joint-lr2e5-devtools", 2.193649959389252),
            "docs-dev": ("runs/r18-9b-joint-lr2e5-docs", 2.193649959389252),
            "longdoc-dev": ("runs/r29-9b-r18a-longdoc", 2.193649959389252),
            "tv4-test": ("runs/locked/kev-9b-r27-ungated/transfer", 2.193649959389252),
            "hard-test": ("runs/r27c-9b-cand-hardtest", 2.193649959389252),
            "devtools-test": ("runs/r27c-9b-cand-devtest", 2.193649959389252),
            "docs-test": ("runs/r27c-9b-cand-docs1test", 2.193649959389252),
            "r3-test": ("runs/r18-9b-joint-lr2e5-r3test", 2.193649959389252),
        },
        "report_refs": {
            "v7-test": ("runs/release/kev-9b-r27.json", "candidate.locked_decision"),
            "breadth-test": ("runs/release/kev-9b-r27.json", "candidate.breadth_test"),
        },
        "cand_only": ["tv9-test", "longdoc-test"],
    },
}


def get_nested(d: dict, dotted: str) -> dict:
    cur = d
    for k in dotted.split("."):
        cur = cur[k]
    return cur


def load_served_rows(dir_path: Path, temp_override: float | None = None):
    rows_file = dir_path / "rows.json"
    if not rows_file.exists():
        return None
    raw_rows = [r for r in read_json(rows_file) if r["id"] not in DROP_IDS]
    if temp_override is not None:
        return served_at(raw_rows, temp_override)
    return [r for r in raw_rows if r["variant"] == "clean" and r["source"] != "unknowable"]


def load_cand_metrics(cand_dir: Path) -> dict | None:
    cand_rows = load_served_rows(cand_dir, temp_override=None)
    if cand_rows is not None:
        return metrics(cand_rows)
    rep_path = cand_dir / "report.json"
    if rep_path.exists():
        return read_json(rep_path)["clean"]
    return None


def run_scale(scale: str, cand_prefix_override: str | None, self_check: bool):
    spec = SCALE_SPECS[scale]
    prefix = cand_prefix_override or spec["default_prefix"]
    print(f"\n### {spec['title']}")
    print("| Suite | Split | Official Acc | Official Brier | Official ECE | SOTA Acc | SOTA Brier | SOTA ECE | Paired Acc Delta [95% CI] |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---|")

    for key, (rep_rel, dotted) in spec.get("dev_report_only", {}).items():
        rep_path = ROOT / rep_rel
        if not rep_path.exists():
            continue
        ref_m = get_nested(read_json(rep_path), dotted)
        if self_check:
            print(f"| {key} | ref-dev | {ref_m['acc']:.4f} | — | — | — | — | — | n={ref_m['n']} |")
            continue
        cm = load_cand_metrics(ROOT / f"{prefix}-{key}")
        if cm is not None:
            print(f"| {key} | dev | {ref_m['acc']:.4f} | — | — | **{cm['acc']:.4f}** | **{cm['brier']:.4f}** | **{cm['ece']:.4f}** | `{cm['acc'] - ref_m['acc']:+.4f}` (report-only ref) |")

    for key, (ref_rel, ref_t) in spec["row_refs"].items():
        ref_rows = load_served_rows(ROOT / ref_rel, temp_override=ref_t)
        if ref_rows is None:
            continue
        ref_aud = [r for r in ref_rows if r["source"] not in BREADTH_EXCLUDE] if key == "breadth-dev" else None
        ref_m = metrics(ref_rows)
        sp = "test" if key.endswith("-test") else "dev"
        if self_check:
            print(f"| {key} | ref-{sp} | {ref_m['acc']:.4f} | {ref_m['brier']:.4f} | {ref_m['ece']:.4f} | — | — | — | n={len(ref_rows)} |")
            if ref_aud is not None:
                am = metrics(ref_aud)
                print(f"| breadth-dev (audited) | ref-dev | {am['acc']:.4f} | {am['brier']:.4f} | {am['ece']:.4f} | — | — | — | n={len(ref_aud)} |")
            continue

        cand_dir = ROOT / f"{prefix}-{key}"
        cand_rows = load_served_rows(cand_dir, temp_override=None)
        if cand_rows is not None:
            cand_m = metrics(cand_rows)
            boot = paired_bootstrap(cand_rows, ref_rows, samples=2000, seed=0, metric="acc", aggregation="micro")
            lo, hi = boot["ci95"]
            print(f"| {key} | {sp} | {ref_m['acc']:.4f} | {ref_m['brier']:.4f} | {ref_m['ece']:.4f} | "
                  f"**{cand_m['acc']:.4f}** | **{cand_m['brier']:.4f}** | **{cand_m['ece']:.4f}** | "
                  f"`{boot['micro_acc_delta']:+.4f}` [`{lo:+.4f}`, `{hi:+.4f}`] |")
            if ref_aud is not None:
                cand_aud = [r for r in cand_rows if r["source"] not in BREADTH_EXCLUDE]
                am_ref, am_cand = metrics(ref_aud), metrics(cand_aud)
                ab = paired_bootstrap(cand_aud, ref_aud, samples=2000, seed=0, metric="acc", aggregation="micro")
                print(f"| breadth-dev (audited) | dev | {am_ref['acc']:.4f} | {am_ref['brier']:.4f} | {am_ref['ece']:.4f} | "
                      f"**{am_cand['acc']:.4f}** | **{am_cand['brier']:.4f}** | **{am_cand['ece']:.4f}** | "
                      f"`{ab['micro_acc_delta']:+.4f}` [`{ab['ci95'][0]:+.4f}`, `{ab['ci95'][1]:+.4f}`] |")
        else:
            cand_m = load_cand_metrics(cand_dir)
            if cand_m is not None:
                print(f"| {key} | {sp} | {ref_m['acc']:.4f} | {ref_m['brier']:.4f} | {ref_m['ece']:.4f} | "
                      f"**{cand_m['acc']:.4f}** | **{cand_m['brier']:.4f}** | **{cand_m['ece']:.4f}** | "
                      f"`{cand_m['acc'] - ref_m['acc']:+.4f}` (summary-only) |")

    for key, (rep_rel, dotted) in spec["report_refs"].items():
        rep_path = ROOT / rep_rel
        if not rep_path.exists():
            continue
        ref_m = get_nested(read_json(rep_path), dotted)
        if self_check:
            print(f"| {key} | ref-test | {ref_m['acc']:.4f} | {ref_m['brier']:.4f} | {ref_m['ece']:.4f} | — | — | — | n={ref_m['n']} |")
            continue
        cand_m = load_cand_metrics(ROOT / f"{prefix}-{key}")
        if cand_m is not None:
            print(f"| {key} | test | {ref_m['acc']:.4f} | {ref_m['brier']:.4f} | {ref_m['ece']:.4f} | "
                  f"**{cand_m['acc']:.4f}** | **{cand_m['brier']:.4f}** | **{cand_m['ece']:.4f}** | "
                  f"`{cand_m['acc'] - ref_m['acc']:+.4f}` (report-only ref) |")

    if not self_check:
        for cand_key in spec["cand_only"]:
            cand_m = load_cand_metrics(ROOT / f"{prefix}-{cand_key}")
            if cand_m is not None:
                print(f"| {cand_key} | test | — | — | — | "
                      f"**{cand_m['acc']:.4f}** | **{cand_m['brier']:.4f}** | **{cand_m['ece']:.4f}** | "
                      f"n={cand_m['n']} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=("0.8b", "4b", "9b", "all"), default="all", help="model scale to compare")
    ap.add_argument("--cand_prefix", default=None, help="override candidate benchmark prefix (e.g. runs/sota9b)")
    ap.add_argument("--self_check", action="store_true", help="verify Official Kev reference rows/reports load cleanly")
    a = ap.parse_args()

    scales = ("0.8b", "4b", "9b") if a.scale == "all" else (a.scale,)
    for sc in scales:
        run_scale(sc, a.cand_prefix if len(scales) == 1 else None, a.self_check)


if __name__ == "__main__":
    main()
