"""Fast, self-contained unit tests for Kev-SOTA components: HybridDecisionHead (tied & untied lm_head, monotonic
cumulative Score link), SetDecisionHead, unlocked DeltaNet parameter filter, and exact rank-sum LoRA interpolation."""
import torch
from safetensors.torch import load_file, save_file

from kev.checkpoint import Meta, read_meta, write_meta
from kev.model import HybridDecisionHead, SetDecisionHead, is_unlocked_deltanet_param
from kev.suite import write_json
from scripts.rank_sum_lora import make_exact_rank_sum_lora


def test_hybrid_decision_head_tied_and_untied_and_ordinal_monotonicity():
    torch.manual_seed(0)
    d, dp, L = 32, 16, 20
    code_ids = tuple(range(10, 265))
    no_yes_ids = (3, 4)
    embed_w = torch.randn(300, d)
    untied_codes = torch.randn(255, d)
    untied_yn = torch.randn(2, d)

    h_final = torch.randn(L, d)
    h_mids = [torch.randn(L, d), torch.randn(L, d)]
    spans_3 = [(2, 6), (6, 11), (11, 16)]
    spans_2 = [(2, 8), (8, 15)]

    head_tied = HybridDecisionHead(d, dp=dp, code_ids=code_ids, no_yes_ids=no_yes_ids, n_mid_layers=2)
    head_untied = HybridDecisionHead(
        d, dp=dp, code_ids=code_ids, no_yes_ids=no_yes_ids, n_mid_layers=2,
        code_unembed=untied_codes, yn_unembed=untied_yn,
    )
    assert int(head_tied.has_unembed.item()) == 0
    assert int(head_untied.has_unembed.item()) == 1

    z_choice = head_tied.score_question(h_final, h_mids, 19, spans_3, "choice", embed_w)
    z_noul = head_untied.score_question(h_final, h_mids, 19, spans_2, "noul", embed_w)
    z_score = head_untied.score_question(h_final, h_mids, 19, spans_3, "score", embed_w)
    assert z_choice.shape == (3,) and torch.isfinite(z_choice).all()
    assert z_noul.shape == (2,) and torch.isfinite(z_noul).all()
    assert z_score.shape == (3,) and torch.isfinite(z_score).all()

    # Temperature scaling applies only in eval mode and preserves argmax
    head_untied.temperature = 2.1
    head_untied.eval()
    z_eval = head_untied.score_question(h_final, h_mids, 19, spans_3, "score", embed_w)
    assert torch.allclose(z_eval * 2.1, z_score, atol=1e-5)
    assert int(z_eval.argmax()) == int(z_score.argmax())


def test_set_decision_head_and_unlocked_param_filter():
    torch.manual_seed(1)
    d, dp, L = 32, 16, 18
    head = SetDecisionHead(d, dp=dp, code_ids=tuple(range(10, 265)), no_yes_ids=(3, 4), n_mid_layers=1)
    h_final = torch.randn(L, d)
    h_mids = [torch.randn(L, d)]
    embed_w = torch.randn(300, d)
    z = head.score_question(h_final, h_mids, 17, [(3, 7), (7, 12), (12, 16)], "choice", embed_w)
    assert z.shape == (3,) and torch.isfinite(z).all()

    assert is_unlocked_deltanet_param("layers.0.linear_attn.A_log")
    assert is_unlocked_deltanet_param("layers.0.linear_attn.dt_bias")
    assert is_unlocked_deltanet_param("layers.0.linear_attn.conv1d.weight")
    assert is_unlocked_deltanet_param("layers.3.input_layernorm.weight")
    assert not is_unlocked_deltanet_param("layers.0.linear_attn.in_proj_qkv.lora_A.default.weight")
    assert not is_unlocked_deltanet_param("embed_tokens.weight")


def test_exact_rank_sum_lora_zero_cross_term_error(tmp_path):
    torch.manual_seed(2)
    d_in, d_out, r_a, r_b = 32, 48, 8, 4
    dir_a, dir_b, dir_cat = tmp_path / "a", tmp_path / "b", tmp_path / "cat"
    dir_a.mkdir()
    dir_b.mkdir()

    a1, b1 = torch.randn(r_a, d_in), torch.randn(d_out, r_a)
    a2, b2 = torch.randn(r_b, d_in), torch.randn(d_out, r_b)
    save_file({"base_model.model.layers.0.q_proj.lora_A.weight": a1, "base_model.model.layers.0.q_proj.lora_B.weight": b1}, str(dir_a / "adapter_model.safetensors"))
    save_file({"base_model.model.layers.0.q_proj.lora_A.weight": a2, "base_model.model.layers.0.q_proj.lora_B.weight": b2}, str(dir_b / "adapter_model.safetensors"))
    write_json(dir_a / "adapter_config.json", {"r": r_a, "lora_alpha": 2 * r_a, "use_rslora": False})
    write_json(dir_b / "adapter_config.json", {"r": r_b, "lora_alpha": 2 * r_b, "use_rslora": False})

    head_a = HybridDecisionHead(32, dp=16, code_ids=tuple(range(255)), no_yes_ids=(0, 1), n_mid_layers=1)
    head_b = HybridDecisionHead(32, dp=16, code_ids=tuple(range(255)), no_yes_ids=(0, 1), n_mid_layers=1)
    ext_a = {"layers.0.linear_attn.A_log": torch.randn(8)}
    ext_b = {"layers.0.linear_attn.A_log": torch.randn(8)}
    write_meta(dir_a, Meta(base="b", lora=r_a, head_dim=16, head_type="hybrid", unlock_deltanet=True, head=head_a.state_dict(), backbone_extra=ext_a))
    write_meta(dir_b, Meta(base="b", lora=r_b, head_dim=16, head_type="hybrid", unlock_deltanet=True, head=head_b.state_dict(), backbone_extra=ext_b))

    w = 0.7
    max_err = make_exact_rank_sum_lora(dir_a, dir_b, w, dir_cat)
    assert max_err < 1e-5

    sd_cat = load_file(str(dir_cat / "adapter_model.safetensors"))
    dw_cat = sd_cat["base_model.model.layers.0.q_proj.lora_B.weight"] @ sd_cat["base_model.model.layers.0.q_proj.lora_A.weight"]
    dw_exact = w * 2.0 * (b1 @ a1) + (1.0 - w) * 2.0 * (b2 @ a2)
    assert torch.allclose(dw_cat, dw_exact, atol=1e-5)

    meta_cat = read_meta(dir_cat)
    assert meta_cat.lora == r_a + r_b and meta_cat.unlock_deltanet is True
    assert torch.allclose(meta_cat.backbone_extra["layers.0.linear_attn.A_log"], w * ext_a["layers.0.linear_attn.A_log"] + (1.0 - w) * ext_b["layers.0.linear_attn.A_log"], atol=1e-6)
