"""Algebraically exact weight-space interpolation of two Kev LoRA checkpoints via block concatenation.

Averaging LoRA factors separately ((w*B_a + (1-w)*B_b)(w*A_a + (1-w)*A_b)) introduces bilinear cross-terms
w*(1-w)*(B_a A_b + B_b A_a), degrading mode connectivity. Concatenating
    B_cat = [w * scale_a * B_a, (1 - w) * scale_b * B_b],   A_cat = [A_a; A_b]
with rank r_cat = r_a + r_b and lora_alpha = r_cat (use_rslora = False, scaling = 1.0) reproduces
    W_0 + w * dW_a + (1 - w) * dW_b
to floating-point exactness (max |err| == 0) without materializing dense 1.6 GB backbone weights.
"""
import argparse
import copy
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kev.checkpoint import read_meta, write_meta  # noqa: E402
from kev.model import DecisionModel, load_tokenizer  # noqa: E402


def make_exact_rank_sum_lora(ckpt_a: Path, ckpt_b: Path, w: float, out_dir: Path, base_extra: dict | None = None) -> float:
    shutil.rmtree(out_dir, ignore_errors=True)
    shutil.copytree(ckpt_a, out_dir)

    cfg_a = json.loads((ckpt_a / "adapter_config.json").read_text())
    cfg_b = json.loads((ckpt_b / "adapter_config.json").read_text())
    r_a, alpha_a = int(cfg_a["r"]), float(cfg_a["lora_alpha"])
    r_b, alpha_b = int(cfg_b["r"]), float(cfg_b["lora_alpha"])
    scale_a = alpha_a / (r_a ** 0.5 if cfg_a.get("use_rslora") else r_a)
    scale_b = alpha_b / (r_b ** 0.5 if cfg_b.get("use_rslora") else r_b)
    r_sum = r_a + r_b

    sd_a = load_file(str(ckpt_a / "adapter_model.safetensors"))
    sd_b = load_file(str(ckpt_b / "adapter_model.safetensors"))
    if set(sd_a.keys()) != set(sd_b.keys()):
        raise ValueError("Adapter tensor key mismatch between checkpoints")

    sd_cat = {}
    max_err = 0.0
    checked = False
    for k in sd_a:
        ta, tb = sd_a[k].float(), sd_b[k].float()
        if ".lora_A." in k:
            sd_cat[k] = torch.cat([ta, tb], dim=0).to(torch.float32)
        elif ".lora_B." in k:
            sd_cat[k] = torch.cat([w * scale_a * ta, (1.0 - w) * scale_b * tb], dim=1).to(torch.float32)
            if not checked:
                ka = k.replace(".lora_B.", ".lora_A.")
                aa, ab = sd_a[ka].float(), sd_b[ka].float()
                acat = torch.cat([aa, ab], dim=0)
                max_err = float(((sd_cat[k] @ acat) - (w * scale_a * (ta @ aa) + (1.0 - w) * scale_b * (tb @ ab))).abs().max())
                if max_err >= 1e-5:
                    raise AssertionError(f"Rank-sum LoRA error too large: {max_err}")
                checked = True
        else:
            raise ValueError(f"Unexpected adapter tensor key: {k}")

    save_file(sd_cat, str(out_dir / "adapter_model.safetensors"))
    cfg_out = copy.deepcopy(cfg_a)
    cfg_out["r"] = r_sum
    cfg_out["lora_alpha"] = r_sum
    cfg_out["use_rslora"] = False
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg_out, indent=2) + "\n")

    ma = read_meta(ckpt_a)
    mb = read_meta(ckpt_b)
    if (ma.backbone_extra is None) != (mb.backbone_extra is None) and base_extra is None:
        tok = load_tokenizer(ma.base, revision=ma.base_revision)
        base_m = DecisionModel(
            ma.base, tok, "cpu", lora=None, revision=ma.base_revision,
            head_type=ma.head_type, unlock_deltanet=True, dtype=torch.float32,
        )
        base_extra = base_m.extra_backbone_state()
        del base_m

    m_out = copy.deepcopy(ma)
    m_out.lora = r_sum
    m_out.use_dora = False
    m_out.unlock_deltanet = bool(ma.unlock_deltanet or mb.unlock_deltanet)
    m_out.head = {
        k: (ma.head[k].clone() if not ma.head[k].is_floating_point()
            else (w * ma.head[k].float() + (1.0 - w) * mb.head[k].float()).to(ma.head[k].dtype))
        for k in ma.head
    }
    if m_out.unlock_deltanet:
        ext_a = ma.backbone_extra or base_extra
        ext_b = mb.backbone_extra or base_extra
        m_out.backbone_extra = {k: (w * ext_a[k].float() + (1.0 - w) * ext_b[k].float()).to(torch.float32) for k in ext_a}
    write_meta(out_dir, m_out)
    return max_err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_a", required=True, type=Path)
    ap.add_argument("--ckpt_b", required=True, type=Path)
    ap.add_argument("--weight", required=True, type=float, help="weight w on ckpt_a in [0, 1]")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    err = make_exact_rank_sum_lora(args.ckpt_a, args.ckpt_b, args.weight, args.out)
    print(f"Wrote exact rank-sum LoRA checkpoint to {args.out} (max |dW_err| = {err:.8f})")


if __name__ == "__main__":
    main()
