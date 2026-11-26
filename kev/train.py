"""LoRA fine-tune of the decision model on labelled requests (a frozen suite's training partition, records built on the
fly from the public sources, or your own JSONL), with the pointer head trained from scratch. `--full_ft 1` trains the
whole backbone instead (kev.full_ft: bf16 weights, fp32 masters; several GPUs through torchrun + FSDP2).

    uv run python -m kev.train --suite evals/v7/decision-v7 --out runs/<name>          # what studies run
    uv run python -m kev.train --n_per_source 40 --accum 4 --out runs/smoke               # ~1 min smoke test
    uv run python -m kev.train --data mine.jsonl --init_from jaredpalmer/kev-4b --lr 2e-5 --out runs/mine   # delta
    torchrun --standalone --nproc_per_node 8 -m kev.train --full_ft 1 --weights_dtype bf16 --dtype bf16 --checkpointing 1 ...

Batch size is small (variable-length records with custom masks) and gradients are accumulated over --accum micro-batches
(per rank: a step sees accum x batch x world size records).
"""
import argparse, contextlib, dataclasses, json, math, os, random, resource, shutil, sys, time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import torch
import torch.nn.functional as F
from . import full_ft
from .checkpoint import Checkpoint, Meta, write_meta
from .contrastive import paired_flip
from .device import DEVICE_HELP, DEVICES, allocated_bytes, empty_cache, select, sync
from .data import EVAL_ONLY, build, augment, load_records, materialize, none_pair, source_seed
from .metrics import ece
from .suite import SYNTHETIC_SOURCES, digest, load_split, read_json, read_manifest, validate_training, write_json
from .model import MAX_PACKED, MAX_STATE, MAX_TRAIN_STATE, DecisionModel, fits, load_tokenizer, rows_of, training_context, user_tokens


# --- losses -----------------------------------------------------------------------------------------------------------

def permuted_copy(rec, rng):
    """Re-shuffle options of every Choice question with K>=3; return (record, perms) with perms[q] = new->old index or None."""
    out, perms = {"state": rec["state"], "questions": []}, []
    for q in rec["questions"]:
        if q["qtype"] == "choice" and len(q["options"]) >= 3:
            perm = list(range(len(q["options"]))); rng.shuffle(perm)
            out["questions"].append({**q, "options": [q["options"][j] for j in perm], "label": perm.index(q["label"])}); perms.append(perm)
        else:
            out["questions"].append(q); perms.append(None)
    return out, perms


def question_loss(z, q, dev, ord_w, label_smoothing=0.0, brier_w=0.0, focal_gamma=0.0):
    """Cross-entropy (or cross-entropy against a soft target when the question carries one), optionally plus the
    normalized ranked probability score for ordered levels."""
    options = (label_smoothing, brier_w, focal_gamma)
    if not all(math.isfinite(v) and v >= 0 for v in options) or label_smoothing > 1 or sum(v > 0 for v in options) > 1:
        raise ValueError("choose at most one finite, nonnegative loss modifier; smoothing must be <= 1")
    if q.get("target") is not None:
        t = torch.tensor(q["target"], device=dev, dtype=z.dtype)
        return -(t * F.log_softmax(z, -1)).sum()
    y = torch.tensor([q["label"]], device=dev)
    loss = F.cross_entropy(z[None], y, label_smoothing=label_smoothing)
    if brier_w:
        target = F.one_hot(y[0], len(z)).to(z.dtype)
        loss = loss + brier_w * (F.softmax(z, -1) - target).square().sum()
    if focal_gamma:
        loss = (1 - torch.exp(-loss)).pow(focal_gamma) * loss
    if q["qtype"] == "score" and ord_w > 0:
        p = F.softmax(z, -1)
        observed_cdf = (torch.arange(len(p) - 1, device=dev) >= q["label"]).to(p.dtype)
        loss = loss + ord_w * (p.cumsum(-1)[:-1] - observed_cdf).square().mean()
    return loss


def anchor_loss(z, q, target, dev):
    """KL(teacher || student) for one question, teacher = frozen base zero-shot distribution keyed by option key.
    Skips (returns None) when the current option set is not exactly the teacher's (e.g. a none-option was inserted)."""
    if target is None or set(target) != set(q["keys"]): return None
    t = torch.tensor([target[k] for k in q["keys"]], device=dev, dtype=torch.float32).clamp_min(1e-6); t = t / t.sum()
    return F.kl_div(F.log_softmax(z, -1), t, reduction="sum")


def permutation_kl(z1, z2, perm, dev):
    """Symmetric KL between one question's predictions under two option orders; perm maps the second order's positions
    back to the first (perms from permuted_copy)."""
    lp1 = F.log_softmax(z1, -1); lp2 = F.log_softmax(z2, -1)[torch.tensor([perm.index(j) for j in range(len(perm))], device=dev)]
    return 0.5 * (F.kl_div(lp2, lp1, log_target=True, reduction="sum") + F.kl_div(lp1, lp2, log_target=True, reduction="sum"))


def accumulation_records(n, batch, accum, microbatch):
    start = (microbatch // accum) * accum * batch
    return min(accum * batch, n - start)


# --- data -------------------------------------------------------------------------------------------------------------

def training_requests(a, tok, manifest, holdout):
    """The labelled requests one run trains on: the suite's training partition, records built from the public sources,
    or the user's own file (optionally with a replay sample from the suite); filtered to the training context, checked
    against the eval-only policy, then the ablation knobs (--train_sources, --public_frac, --synthetic_repeat)."""
    # the suite's rules (declared trainable sources, no held-out structures) apply to every record taken from it
    if a.data:
        reqs = load_records(a.data)
        if a.replay:
            pool = load_split(a.suite, "train"); replay = random.Random(f"replay:{a.seed}").sample(pool, min(a.replay, len(pool)))
            validate_training(replay, manifest)
            print(f"replay: {len(replay)} of {len(pool)} suite training records mixed with {len(reqs)} from {a.data}", flush=True)
            reqs = reqs + replay
    elif manifest:
        reqs = load_split(a.suite, "train"); validate_training(reqs, manifest)
    else:
        reqs = build(a.n_per_source, "train", a.seed, exclude=holdout)
    if not manifest or a.data:
        # frozen suites are filtered to the training context when they are frozen (kev.suite.select_unique); records built
        # on the fly here are not, so apply the same rule instead of letting the strict encoder abort the run (issue #5)
        kept = [r for r in reqs if fits(materialize(r), tok, coded_options=(getattr(a, "head_type", "pointer") != "pointer"), **training_context(a.max_state))]
        if len(kept) < len(reqs):
            c = training_context(a.max_state)
            print(f"dropped {len(reqs) - len(kept)} of {len(reqs)} records that exceed the training context "
                  f"({c['max_state']} state / {c['max_branch']} branch / {c['max_packed']} packed tokens)", flush=True)
        reqs = kept
    if not reqs:
        raise ValueError("empty training set")
    eval_only = set(EVAL_ONLY) | set(manifest.get("eval_only_sources", []) if manifest else [])
    forbidden = {r["_meta"]["source"] for r in reqs} & eval_only
    if forbidden:
        raise ValueError(f"training data contains eval-only sources: {sorted(forbidden)}")
    if a.train_sources:
        wanted = set(a.train_sources.split(","))
        unknown = wanted - {r["_meta"]["source"] for r in reqs}
        if unknown: raise ValueError(f"--train_sources not in the training partition: {sorted(unknown)}")
        reqs = [r for r in reqs if r["_meta"]["source"] in wanted]
        print(f"ablation: training on {sorted(wanted)} -> {len(reqs)} records", flush=True)
    if a.public_frac < 1:
        mix_rng = random.Random(source_seed(a.seed, "public_frac"))
        public = [r for r in reqs if r["_meta"]["source"] not in SYNTHETIC_SOURCES]; synth = [r for r in reqs if r["_meta"]["source"] in SYNTHETIC_SOURCES]
        keep = sorted(mix_rng.sample(range(len(public)), int(round(a.public_frac * len(public)))))
        reqs = [public[i] for i in keep] + synth
        print(f"mix: public_frac {a.public_frac} -> {len(keep)} public + {len(synth)} synthetic records", flush=True)
    if a.synthetic_repeat > 1:
        extra = [r for r in reqs if r["_meta"]["source"] in SYNTHETIC_SOURCES] * (a.synthetic_repeat - 1)
        reqs = reqs + extra
        print(f"mix: synthetic_repeat {a.synthetic_repeat} -> +{len(extra)} records", flush=True)
    return reqs


@dataclass(eq=False)   # identity, so batch.index(v) finds this very variant
class Variant:
    """One encoded training example: an augmented copy of a source request, with the request's id and source kept for
    the anchor lookup, and optionally the same record under a second option order for the permutation KL."""
    rec: dict
    enc: dict
    request_id: str
    source: str
    permuted: tuple | None = None   # (encoding under the other order, perms from permuted_copy)
    share: float = 1.0              # the part of its variant this is, when --row_budget split the variant's questions (row_passes)
    pair_id: str | None = None
    sibling: str | None = None
    none_role: str | None = None    # "present" or "absent" for none_pair siblings

    @property
    def tokens(self):
        return len(self.enc["ids"]) + (len(self.permuted[0]["ids"]) if self.permuted else 0)


def shuffle_with_pairs(reqs, rng, keep_pairs=False):
    if not keep_pairs:
        rng.shuffle(reqs)
        return
    by_pair, groups = {}, []
    for r in reqs:
        pid = (r.get("_meta") or {}).get("pair_id")
        if pid:
            if pid not in by_pair:
                grp = []
                by_pair[pid] = grp
                groups.append(grp)
            by_pair[pid].append(r)
        else:
            groups.append([r])
    for grp in groups:
        if len(grp) > 1:
            rng.shuffle(grp)
    rng.shuffle(groups)
    reqs[:] = [r for grp in groups for r in grp]


def shape(enc):
    """(state tokens, branch tokens of each question) of an encoding (kev.model.rows_of)."""
    state, _, rows = rows_of(enc)
    return len(state), [len(r["ids"]) for r in rows]


def pass_tokens(shapes, shared):
    """Padded tokens of one forward pass over records of these shapes: in the row form, rows x the longest row (the state
    once per question); with a shared prefix (kev.shared_prefix), states x the longest state + branches x the longest branch."""
    if shared: return len(shapes) * max(s for s, _ in shapes) + sum(len(b) for _, b in shapes) * max(x for _, b in shapes for x in b)
    rows = [s + x for s, branches in shapes for x in branches]
    return len(rows) * max(rows)


def question_parts(enc, budget, shared):
    """--row_budget: a record's questions in consecutive groups whose pass fits `budget` tokens (a single question always
    fits: its row is at most kev.model.MAX_TRAIN_STATE + a branch); one group without a budget."""
    state, branches = shape(enc)
    if not budget: return [list(range(len(branches)))]
    parts = [[]]
    for q in range(len(branches)):
        if parts[-1] and pass_tokens([(state, [branches[i] for i in parts[-1] + [q]])], shared) > budget: parts.append([])
        parts[-1].append(q)
    return parts


NONE_OPTION_CHARS = 64   # a none-pair sibling's extra option, in the characters microbatch_plan measures (kev.data.NONE_OPTIONS' longest is shorter)


def microbatch_plan(reqs, a, world, rank, pairs=None, shapes=None):
    """This rank's micro-batches for one epoch of `reqs` (already shuffled), in order: (records, records in its optimizer
    step over all ranks, whether that step ends after it). Every rank gets the same number of micro-batches in every
    step (FSDP2's collectives line up) and each record is seen once per epoch (the last step wraps around to fill every
    rank, as full_ft.rank_share does).
    Plain: `--batch` consecutive records of this rank's share per micro-batch, `--accum` micro-batches per step.
    --length_sort 1: each step's records (batch x accum x world) are cut, in length order, into accum x world runs of
    neighbours whose largest padded cost (pass_tokens) is as small as possible (sizes vary: one long record, or many short
    ones), and the k-th micro-batch of every rank is one of the k-th costliest runs, so micro-batches pad little and the
    ranks, which wait for the slowest at every layer, run similar loads. A step still sees the same records (the same
    gradient up to summation order). Characters stand in for tokens (known before encoding). On the SFT corpus's shapes
    (8 ranks, 128 records per step) the ranks' critical path is 1.4x the real tokens; plain length order, a fixed --batch
    of neighbours, left it 4.3x (a few 6k-token states among many short public records).
    pairs (--none_pair_max_state: the records whose none-pair siblings this epoch trains, by id(), from none_pairs): each
    such record's cost also counts its two siblings (its state twice more, each with its longest Choice question and one
    more option), so a micro-batch's real padded tokens stay within the cost the runs were cut to. Without it the siblings
    of --p_none_pair are not in the cost: on long states they tripled a pass past the GPU (round 21's projection).
    shapes (--pass_tokens_max, from plan_shapes: {id(record): the token shapes of every variant it trains this epoch,
    siblings included}): the runs are cut on those exact padded tokens instead of characters, and a step whose costliest
    run is over --pass_tokens_max gets one more micro-batch per rank (every rank the same count), until none is. Round 21
    ran out of memory on a characters plan: a token-dense state (PII text, ~2 characters per token) set the padding of 16
    states (8 records and their siblings) at 5,877 tokens: 98.7k padded tokens in a slot whose other passes, costed the
    same in characters, held 33-50k."""
    if not a.length_sort:
        mine = full_ft.rank_share(reqs, rank, world)
        n = math.ceil(len(mine) / a.batch)
        return [(mine[mb * a.batch:(mb + 1) * a.batch], world * accumulation_records(len(mine), a.batch, a.accum, mb), (mb + 1) % a.accum == 0 or mb + 1 == n)
                for mb in range(n)]
    ceiling = a.pass_tokens_max if shapes is not None else 0
    if shapes is None:
        shapes = {id(r): [(len(json.dumps(r["state"], ensure_ascii=False)), [len(json.dumps(q, ensure_ascii=False)) for q in r["questions"].values()])] for r in reqs}
        for r in reqs if pairs else ():
            if id(r) in pairs:   # a sibling: the state again with one Choice (at most the longest) and a none option
                choice = max(len(json.dumps(q, ensure_ascii=False)) for q in r["questions"].values() if q["type"] == "choice")
                shapes[id(r)] += [(shapes[id(r)][0][0], [choice + NONE_OPTION_CHARS])] * 2
    cost = lambda rs: pass_tokens([s for r in rs for s in shapes[id(r)]], a.shared_prefix)
    if ceiling and (over := [r for r in reqs if cost([r]) > ceiling]):
        worst = max(over, key=lambda r: cost([r]))
        raise ValueError(f"{len(over)} record(s) need more than --pass_tokens_max {ceiling} padded tokens on their own (the largest, "
                         f"{worst['_meta']['id']}, {cost([worst])}): raise the ceiling or lower --max_state")
    plan, per_step = [], a.batch * a.accum * world
    for start in range(0, len(reqs), per_step):
        step = reqs[start:start + per_step]
        m = math.ceil(len(step) / (world * a.batch))   # micro-batches per rank: accum, fewer in a short last step
        step += step[:max(0, world * m - len(step))]    # so no micro-batch is empty; the repeats count in len(step), the
                                                         # step's loss normaliser, as rank_share's do in the plain path
        if getattr(a, "pair_w", 0.0) > 0:
            pcost = {}
            for r in step:
                pid = (r.get("_meta") or {}).get("pair_id")
                if pid: pcost[pid] = max(pcost.get(pid, 0), cost([r]))
            key_fn = lambda r: (pcost.get((r.get("_meta") or {}).get("pair_id"), cost([r])), (r.get("_meta") or {}).get("pair_id") or "")
        else:
            key_fn = lambda r: cost([r])
        runs = balanced_runs(sorted(step, key=key_fn, reverse=True), world * m, cost)
        while ceiling and max(map(cost, runs)) > ceiling:   # ends: world * m runs of one record each are all within it
            m += 1
            # a step with fewer records than runs (a short last step) repeats its cheapest, counted like the fill above
            step += sorted(step, key=lambda r: cost([r]))[:max(0, world * m - len(step))]
            runs = balanced_runs(sorted(step, key=key_fn, reverse=True), world * m, cost)
        runs = sorted(runs, key=cost, reverse=True)
        plan += [(runs[k * world + rank], len(step), k == m - 1) for k in range(m)]
    return plan


def balanced_runs(items, n, cost):
    """`items` cut into exactly n consecutive non-empty runs, the costliest as cheap as a greedy cut allows (binary search
    on the cap); when the cap leaves fewer runs, the costliest splittable run is halved until there are n."""
    def cut(cap):
        runs = [[]]
        for item in items:
            if runs[-1] and cost(runs[-1] + [item]) > cap: runs.append([])
            runs[-1].append(item)
        return runs
    low, high = max(cost([item]) for item in items), cost(items)
    while low < high:
        mid = (low + high) // 2
        if len(cut(mid)) <= n: high = mid
        else: low = mid + 1
    runs = cut(low)
    while len(runs) < n:
        run = max((r for r in runs if len(r) > 1), key=cost)
        at = runs.index(run); runs[at:at + 1] = [run[:len(run) // 2], run[len(run) // 2:]]
    return runs


def row_passes(batch, budget, shared):
    """--row_budget: a micro-batch's variants in forward/backward passes of at most `budget` padded tokens (pass_tokens),
    longest first; [batch] without a budget. The loss is a sum over variants (a split record's parts carry their share of
    its mean), so the gradient is the same sum, but only one pass's activations are alive at a time: on one H200 a 27B's
    bf16 weights and gradients leave ~35 GB; the first probe, with passes of up to 16k tokens, ran out of memory."""
    if not budget: return [batch]
    passes = []   # [variants, their shapes]
    for v in sorted(batch, key=lambda v: pass_tokens([shape(v.enc)], shared), reverse=True):
        if passes and pass_tokens(passes[-1][1] + [shape(v.enc)], shared) <= budget:
            passes[-1][0].append(v); passes[-1][1].append(shape(v.enc))
        else:
            passes.append([[v], [shape(v.enc)]])
    return [p[0] for p in passes]


def state_token_counts(tok, reqs):
    """{id(record): state tokens} as kev.model.encode counts them: the <state> token plus user_tokens of the materialised
    state (kev.rounds.state_lengths, `state_tokens` in rows); the length --none_pair_max_state gates on."""
    return {id(r): 1 + len(user_tokens(tok, materialize(r)["state"])) for r in reqs}


def none_pairs(a, reqs, epoch, state_tokens):
    """--none_pair_max_state: {id(record)} of the records that train their none-pair siblings this epoch. A record draws
    from its own stream (seed, epoch, record id, "none_pair"), so microbatch_plan knows the siblings before anything is
    encoded; it pairs with probability --p_none_pair when its state has at most none_pair_max_state tokens and it has an
    eligible Choice (kev.data.none_pair returns its pair)."""
    return {id(r) for r in reqs if state_tokens[id(r)] <= a.none_pair_max_state
            and random.Random(source_seed(a.seed, f"{epoch}:{r['_meta']['id']}:none_pair")).random() < a.p_none_pair
            and none_pair(r, random.Random(0))}


def record_variants(req, a, epoch, pairs=None):
    """(the requests one record trains this epoch, its item stream afterwards): the augmented record (fresh permutation /
    none option / distractor per epoch) and its none-pair siblings. pairs None: a record draws its none pair from its own
    item stream with probability --p_none_pair (every recipe before --none_pair_max_state); otherwise exactly the records
    in pairs (by id(), none_pairs) get theirs. encode_batch trains them; plan_shapes measures them."""
    pid = (req.get("_meta") or {}).get("pair_id")
    item_rng = random.Random(source_seed(a.seed, f"{epoch}:{req['_meta']['id']}"))
    if getattr(a, "pair_w", 0.0) > 0 and pid:
        aug_rng = random.Random(source_seed(a.seed, f"{epoch}:pair:{pid}"))
        variants = [augment(req, aug_rng, p_none=0.0, p_none_distract=a.p_none_distract, p_distract=a.p_distract)]
    else:
        variants = [augment(req, item_rng, p_none=a.p_none, p_none_distract=a.p_none_distract, p_distract=a.p_distract)]
    if pairs is None:
        if a.p_none_pair > 0 and item_rng.random() < a.p_none_pair:
            variants += none_pair(req, item_rng)
    elif id(req) in pairs:
        variants += none_pair(req, item_rng)
    return variants, item_rng


def attach_reversed_choices(rec, model, tok, a, limits, max_packed, req_id, epoch):
    """Append antipodally reversed Choice branches ([K-1..0]) onto `rec` in the same shared_prefix pass when within max_packed."""
    if getattr(a, "rev_jsd_w", 0.0) <= 0:
        return rec, None
    rev_rng = random.Random(source_seed(a.seed, f"{epoch}:{req_id}:rev"))
    if rev_rng.random() >= a.perm_frac:
        return rec, None
    extra_qs = []
    for idx, q in enumerate(rec["questions"]):
        K = len(q["options"])
        if q["qtype"] == "choice" and K >= 3:
            perm = list(reversed(range(K)))
            rev_target = [q["target"][j] for j in perm] if q.get("target") is not None else None
            extra_qs.append({
                **q,
                "qid": f"{q['qid']}__rev",
                "options": [q["options"][j] for j in perm],
                "keys": [q["keys"][j] for j in perm],
                "label": perm.index(q["label"]),
                **({"target": rev_target} if rev_target is not None else {}),
                "_rev_of": idx,
                "_rev_perm": perm,
            })
    if not extra_qs:
        return rec, None
    cand = {**rec, "questions": rec["questions"] + extra_qs}
    try:
        enc_cand = model.encode(tok, cand, strict=True, **limits)
    except ValueError:
        return rec, None
    if enc_cand["state_tokens"] > getattr(a, "rev_max_state", 512) or len(enc_cand["ids"]) > max_packed:
        return rec, None
    return cand, enc_cand


def plan_shapes(model, tok, a, reqs, epoch, pairs, state_tokens):
    """--pass_tokens_max: {id(record): [(state tokens, [branch tokens of each question]) of every variant it trains this
    epoch (record_variants: augmented, siblings included)]}, the shapes encode_batch will build, exactly."""
    c = training_context(a.max_state)
    limits = {"max_state": c["max_state"], "max_branch": c["max_branch"]}
    def var_branches(r, v_idx, v):
        rec = materialize(v)
        if v_idx == 0 and getattr(a, "rev_jsd_w", 0.0) > 0 and state_tokens[id(r)] <= getattr(a, "rev_max_state", 512):
            rec_empty, _ = attach_reversed_choices({**rec, "state": ""}, model, tok, a, limits, c["max_packed"] - state_tokens[id(r)] + 1, r["_meta"]["id"], epoch)
            rec = {**rec, "questions": rec_empty["questions"]}
        return [len(row["ids"]) for row in rows_of(model.encode(tok, {**rec, "state": ""}, **limits))[2]]
    return {id(r): [(state_tokens[id(r)], var_branches(r, vi, v)) for vi, v in enumerate(record_variants(r, a, epoch, pairs)[0])] for r in reqs}


def encode_batch(model, tok, a, chunk, epoch, pairs=None):
    """Each request's variants for this epoch (record_variants), optionally a permuted copy for the KL term, encoded
    strictly."""
    out, c = [], training_context(a.max_state)
    limits = {"max_state": c["max_state"], "max_branch": c["max_branch"]}
    for req in chunk:
        meta = req.get("_meta") or {}
        variants, item_rng = record_variants(req, a, epoch, pairs)
        for v_idx, v in enumerate(variants):
            rec = materialize(v)
            enc = None
            if v_idx == 0 and getattr(a, "rev_jsd_w", 0.0) > 0 and not a.row_budget:
                rec, enc = attach_reversed_choices(rec, model, tok, a, limits, c["max_packed"], meta["id"], epoch)
            if enc is None:
                enc = model.encode(tok, rec, strict=True, **limits)
            if len(enc["ids"]) > c["max_packed"]:
                raise ValueError(f"training request exceeds {c['max_packed']} packed tokens")
            parts = question_parts(enc, a.row_budget, a.shared_prefix)
            none_role = "present" if (len(variants) == 3 and v_idx == 1) else ("absent" if (len(variants) == 3 and v_idx == 2) else None)
            for part in parts:   # one part unless --row_budget splits a record whose rows do not fit one pass
                sub = rec if len(parts) == 1 else {**rec, "questions": [rec["questions"][q] for q in part]}
                out.append(Variant(sub, enc if sub is rec else model.encode(tok, sub, strict=True, **limits), meta["id"], meta["source"],
                                   share=len(part) / len(rec["questions"]),
                                   pair_id=meta.get("pair_id") if v_idx == 0 and len(parts) == 1 else None,
                                   sibling=meta.get("sibling") if v_idx == 0 and len(parts) == 1 else None,
                                   none_role=none_role if len(parts) == 1 else None))
        if a.perm_kl > 0 and item_rng.random() < a.perm_frac and any(q["qtype"] == "choice" and len(q["options"]) >= 3 for q in rec["questions"]):
            rec2, perms = permuted_copy(rec, item_rng)
            out[-1].permuted = (model.encode(tok, rec2, strict=True, **limits), perms)
    return out


def counterfactual_pair_terms(batch, logits_b, a, dev):
    """Bias-canceling counterfactual log-odds margin on flip pairs + bounded JSD invariance on filler pairs + none_pair log-odds margin."""
    total, n_terms = 0.0, 0
    by_pid = {}
    by_none = {}
    for v, logits in zip(batch, logits_b):
        if v.pair_id and v.none_role is None:
            by_pid.setdefault(v.pair_id, []).append((v, logits))
        elif v.none_role in ("present", "absent"):
            by_none.setdefault(v.request_id, {})[v.none_role] = (v, logits)

    for grp in by_pid.values():
        if len(grp) != 2 or grp[0][0].request_id == grp[1][0].request_id:
            continue
        (va, la), (vb, lb) = grp
        qb_map = {q["qid"]: (q, z.float()) for q, z in zip(vb.rec["questions"], lb) if "_rev_of" not in q}
        for qa, za_raw in zip(va.rec["questions"], la):
            if "_rev_of" in qa or qa["qid"] not in qb_map or qa.get("target") is not None:
                continue
            qb, zb = qb_map[qa["qid"]]
            if qb.get("target") is not None:
                continue
            za = za_raw.float()
            ka, kb = qa["keys"][qa["label"]], qb["keys"][qb["label"]]
            if ka != kb and ka in qb["keys"] and kb in qa["keys"]:
                lpa, lpb = F.log_softmax(za, -1), F.log_softmax(zb, -1)
                delta = (lpa[qa["keys"].index(ka)] - lpa[qa["keys"].index(kb)]) + (lpb[qb["keys"].index(kb)] - lpb[qb["keys"].index(ka)])
                total = total + F.softplus(getattr(a, "pair_margin", 2.5) - 0.5 * delta)
                n_terms += 1
            elif ka == kb and set(qa["keys"]) == set(qb["keys"]):
                lpa = F.log_softmax(za, -1)
                idx_b = torch.tensor([qb["keys"].index(k) for k in qa["keys"]], device=dev, dtype=torch.long)
                lpb = F.log_softmax(zb, -1)[idx_b]
                m_lp = torch.logaddexp(lpa, lpb) - math.log(2.0)
                jsd = 0.5 * (F.kl_div(m_lp, lpa, log_target=True, reduction="sum") + F.kl_div(m_lp, lpb, log_target=True, reduction="sum"))
                total = total + 2.0 * jsd
                n_terms += 1

    for d in by_none.values():
        if "present" not in d or "absent" not in d:
            continue
        (vp, lp_list), (va, la_list) = d["present"], d["absent"]
        if len(lp_list) != 1 or len(la_list) != 1:
            continue
        qp, zp = vp.rec["questions"][0], lp_list[0].float()
        qa, za = va.rec["questions"][0], la_list[0].float()
        nk = qa["keys"][qa["label"]]
        shared = [k for k in qa["keys"] if k != nk and k in qp["keys"]]
        if nk in qp["keys"] and shared:
            ip_nk = qp["keys"].index(nk)
            ia_nk = qa["keys"].index(nk)
            ip_sh = torch.tensor([qp["keys"].index(k) for k in shared], device=dev, dtype=torch.long)
            ia_sh = torch.tensor([qa["keys"].index(k) for k in shared], device=dev, dtype=torch.long)
            delta_none = (za[ia_nk] - torch.logsumexp(za[ia_sh], dim=0)) - (zp[ip_nk] - torch.logsumexp(zp[ip_sh], dim=0))
            total = total + F.softplus(getattr(a, "none_margin", 2.0) - 0.5 * delta_none)
            n_terms += 1

    return total, n_terms


def batch_loss(model, a, batch, dev, anchors, anchor_sources, autocast):
    """Forward the variants and sum the loss terms: mean question loss per variant, the anchor KL per anchored variant,
    the permutation KL per permuted variant, plus optional counterfactual pair/none losses."""
    terms = Counter()
    permuted = [v for v in batch if v.permuted]
    with autocast:
        logits_b = model.forward_batch([v.enc for v in batch], a.shared_prefix)
        logits2_b = model.forward_batch([v.permuted[0] for v in permuted], a.shared_prefix) if permuted else []
    loss = 0.0
    for v, logits in zip(batch, logits_b):
        qs = v.rec["questions"]
        rev_map = {q["_rev_of"]: (i, q) for i, q in enumerate(qs) if "_rev_of" in q}
        orig_indices = [i for i, q in enumerate(qs) if "_rev_of" not in q]
        q_losses = []
        rev_jsds = []
        for idx in orig_indices:
            q, z = qs[idx], logits[idx].float()
            ql = question_loss(z, q, dev, a.ord_w, a.label_smoothing, a.brier_w, a.focal_gamma)
            if idx in rev_map:
                r_idx, rq = rev_map[idx]
                rz = logits[r_idx].float()
                rql = question_loss(rz, rq, dev, a.ord_w, a.label_smoothing, a.brier_w, a.focal_gamma)
                ql = 0.5 * (ql + rql)
                perm = rq["_rev_perm"]
                lp1 = F.log_softmax(z, -1)
                align_idx = torch.tensor([perm.index(j) for j in range(len(perm))], device=dev, dtype=torch.long)
                lp2 = F.log_softmax(rz, -1)[align_idx]
                m_lp = torch.logaddexp(lp1, lp2) - math.log(2.0)
                jsd = 0.5 * (F.kl_div(m_lp, lp1, log_target=True, reduction="sum") + F.kl_div(m_lp, lp2, log_target=True, reduction="sum"))
                rev_jsds.append(2.0 * jsd)
            q_losses.append(ql)
        ce = sum(q_losses) / max(len(q_losses), 1) * v.share
        terms["ce"] += ce.item(); loss = loss + ce
        if rev_jsds:
            rjsd = sum(rev_jsds) / len(rev_jsds) * v.share
            loss = loss + getattr(a, "rev_jsd_w", 0.0) * rjsd
            terms["kl"] += rjsd.item(); terms["kl_n"] += v.share
        if anchors and v.request_id in anchors and (anchor_sources is None or v.source in anchor_sources):
            kls = [t for t in (anchor_loss(logits[i].float(), qs[i], anchors[v.request_id].get(qs[i]["qid"]), dev) for i in orig_indices) if t is not None]
            if kls:
                kl_a = sum(kls) / len(kls) * v.share; loss = loss + a.anchor_w * kl_a; terms["anchor"] += kl_a.item(); terms["anchor_n"] += v.share
    for v, logits2 in zip(permuted, logits2_b):
        logits = logits_b[batch.index(v)]
        kls = [permutation_kl(z1.float(), z2.float(), perm, dev) for z1, z2, perm in zip(logits, logits2, v.permuted[1]) if perm is not None]
        kl = sum(kls) / len(kls); loss = loss + a.perm_kl * kl; terms["kl"] += kl.item(); terms["kl_n"] += 1
    if getattr(a, "pair_w", 0.0) > 0:
        p_loss, p_n = counterfactual_pair_terms(batch, logits_b, a, dev)
        if p_n > 0:
            loss = loss + getattr(a, "pair_w", 0.0) * p_loss
            terms["pair"] += float(p_loss.item())
            terms["pair_n"] += p_n
    if not torch.isfinite(loss):
        raise ValueError("non-finite training loss")
    return loss, terms


# --- run --------------------------------------------------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--n_per_source", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--head_lr", type=float, default=0.0, help="separate learning rate for the pointer head (0 = same as --lr); the head trains from scratch")
    ap.add_argument("--weight_decay", type=float, default=0.01, help="AdamW weight decay on LoRA and head parameters")
    ap.add_argument("--lora", type=int, default=16)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--holdout", default="", help="comma-separated sources excluded from training (evaluated as out-of-source)")
    ap.add_argument("--perm_kl", type=float, default=0.0, help="weight of symmetric KL between predictions under two option orders")
    ap.add_argument("--perm_frac", type=float, default=0.3, help="fraction of records that get the second permuted forward pass")
    ap.add_argument("--ord_w", type=float, default=0.0, help="weight of ranked probability score for Score questions")
    ap.add_argument("--label_smoothing", type=float, default=0.0, help="hard-label CE smoothing; existing soft targets are unchanged")
    ap.add_argument("--brier_w", type=float, default=0.0, help="weight of sum-squared probability error added to hard-label CE")
    ap.add_argument("--focal_gamma", type=float, default=0.0, help="hard-label CE multiplier (1-p_y)^gamma; 0 is ordinary CE")
    ap.add_argument("--suite", help="frozen suite directory; train only on its training partition")
    ap.add_argument("--train_sources", default="", help="comma-separated subset of the suite's trainable sources (ablations); default all")
    ap.add_argument("--device", choices=("auto", *DEVICES), default="auto", help=DEVICE_HELP)
    ap.add_argument("--batch", type=int, default=1, help="records per forward pass (padded batch); optimizer step every --accum micro-batches")
    ap.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32", help="bf16 = autocast forward with fp32 master weights (CUDA only)")
    ap.add_argument("--weights_dtype", choices=["fp32", "bf16"], default="fp32", help="dtype of the frozen backbone weights. bf16 halves memory and is required by the fused MoE experts "
                                                                                        "(torch._grouped_mm wants bf16); LoRA and head stay fp32 (peft upcasts adapters). The checkpoint records it and is loaded the same way.")
    ap.add_argument("--checkpointing", type=int, choices=[0, 1], default=0)
    ap.add_argument("--option_isolation", type=int, choices=[0, 1], default=0, help="option spans are isolated sub-branches with shared positions (exact permutation invariance)")
    ap.add_argument("--special_embeddings", type=int, choices=[0, 1], default=0, help="also train the embeddings of the 5 delimiter tokens")
    ap.add_argument("--head_dim", type=int, default=256, help="pointer head dimension")
    ap.add_argument("--head_type", choices=["pointer", "hybrid", "hybrid_set"], default="pointer", help="readout architecture: pointer, hybrid, or hybrid_set")
    ap.add_argument("--rev_jsd_w", type=float, default=0.0, help="weight of shared-prefix antipodal reversed-order JSD consistency on Choice questions")
    ap.add_argument("--rev_max_state", type=int, default=512, help="max state tokens for attaching reversed-order Choice branches")
    ap.add_argument("--use_dora", type=int, choices=[0, 1], default=0, help="enable weight-decomposed LoRA (DoRA)")
    ap.add_argument("--unlock_deltanet", type=int, choices=[0, 1], default=0, help="unfreeze Gated DeltaNet A_log, dt_bias, conv1d, and RMSNorm parameters")
    ap.add_argument("--pair_w", type=float, default=0.0, help="weight of counterfactual log-odds flip margin, JSD invariance, and none_pair margin")
    ap.add_argument("--pair_margin", type=float, default=2.5, help="target counterfactual half-log-odds margin (in nats)")
    ap.add_argument("--none_margin", type=float, default=2.0, help="target none_pair half-log-odds margin (in nats)")
    ap.add_argument("--lp_warmup_steps", type=int, default=0, help="LP-FT head-only warmup steps before unfreezing backbone/LoRA")
    ap.add_argument("--ema_decay", type=float, default=0.0, help="EMA decay over trainable parameters (e.g. 0.998; 0 disables)")
    ap.add_argument("--ood_suite", default="", help="optional frozen OOD suite directory evaluated periodically on clean knowable development rows")
    ap.add_argument("--lora_targets", choices=["all", "dense", "attn", "qv"], default="all", help="LoRA module set; fewer modules = less drift from the base; dense = all minus the DeltaNet projections on hybrid bases")
    ap.add_argument("--base_revision", default="", help="pin the base commit when the suite manifest does not pin this base")
    ap.add_argument("--p_none", type=float, default=0.1)
    ap.add_argument("--p_none_distract", type=float, default=0.12)
    ap.add_argument("--p_distract", type=float, default=0.15)
    ap.add_argument("--p_none_pair", type=float, default=0.0, help="fraction of Choice records that additionally emit a none-present/none-absent minimal pair")
    ap.add_argument("--none_pair_max_state", type=int, default=None, help="only records whose state has at most this many tokens emit none pairs (each pair repeats "
                                                                          "the state twice); their siblings count in the --length_sort cost (default: every record, as before)")
    ap.add_argument("--synthetic_repeat", type=int, default=1, help="oversample synthetic policy sources (legacy_policy, compositional, contrastive) this many times per epoch")
    ap.add_argument("--public_frac", type=float, default=1.0, help="deterministic subsample of public-source training records (mix ablations)")
    ap.add_argument("--anchor", default="", help="JSON of frozen-base zero-shot distributions {record_id: {qid: {key: p}}} (kev.anchors); enables the anchoring loss")
    ap.add_argument("--anchor_w", type=float, default=0.0, help="weight of KL(base || model) toward the frozen base model's zero-shot distribution, per anchored question")
    ap.add_argument("--anchor_sources", default="", help="comma-separated sources to anchor (default: every record with a target)")
    ap.add_argument("--out", default="runs/kev")
    ap.add_argument("--data", default="", help="your own labelled requests, one JSON object per line (see kev.data.load_records); an alternative to --suite for fine-tuning, or combined with --suite and --replay")
    ap.add_argument("--max_state", type=int, default=MAX_STATE, help=f"state tokens per training record (default {MAX_STATE}); raising it admits long-state --data records, the packed limit grows by the same amount")
    ap.add_argument("--replay", type=int, default=0, help="with --data and --suite: mix in this many records sampled (by --seed) from the suite's training partition, so a delta fine-tune does not forget the released recipe")
    ap.add_argument("--init_from", default="", help="delta mode: warm-start LoRA and the pointer head from an existing run "
                                                   "(local directory or hub id) instead of starting from the base model; keeps the "
                                                   "released model's in-domain skill while adapting to a new domain")
    ap.add_argument("--full_ft", type=int, choices=[0, 1], default=0, help="train every backbone weight (bf16, fp32 masters in kev.full_ft.MasterAdamW) instead of a LoRA; "
                                                                          "needs --weights_dtype bf16. One GPU: masters in host memory. Under torchrun: FSDP2 across the GPUs")
    ap.add_argument("--row_budget", type=int, default=0, help="padded row tokens per forward/backward pass (0 = the whole micro-batch at once); a micro-batch over it "
                                                              "runs in several passes, a record whose rows do not fit is split by question (long states x many questions)")
    ap.add_argument("--shared_prefix", type=int, choices=[0, 1], default=None, help="hybrid backbones: run each record's state once and its question branches from it "
                                                                                  "(kev.shared_prefix; exact) instead of one row per question; default on with --full_ft 1, off otherwise")
    ap.add_argument("--length_sort", type=int, choices=[0, 1], default=0, help="deal each optimizer step's records into micro-batches balanced by padded length "
                                                                               "(--batch becomes the average; same records per step; see microbatch_plan)")
    ap.add_argument("--pass_tokens_max", type=int, default=0, help="with --length_sort 1: padded tokens (pass_tokens: states x the longest state + branches x the longest "
                                                                   "branch, none-pair siblings included) no forward/backward pass may exceed; the plan cuts on exact "
                                                                   "token shapes and gives a step more micro-batches (every rank the same count) until none does (0 = off)")
    ap.add_argument("--max_steps", type=int, default=0, help="stop after this many optimizer steps (0 = every epoch); the lr schedule spans them")
    ap.add_argument("--save_every_steps", type=int, default=0, help="full-weight: write a resume point (<out>/resume) every N optimizer steps")
    ap.add_argument("--save_every_minutes", type=float, default=0, help="full-weight: write a resume point once this many minutes have passed since the last")
    ap.add_argument("--resume", type=int, choices=[0, 1], default=0, help="full-weight: continue from <out>/resume if it holds a resume point (same arguments), else start")
    ap.add_argument("--stop_after", type=int, default=0, help="full-weight: exit after this optimizer step without saving the checkpoint (a run split across containers; tests)")
    ap.add_argument("--snapshot_fractions", default="", help="full-weight: also write a loadable checkpoint (the final one's files) after these fractions of the optimizer steps, "
                                                             "e.g. 0.25,0.5,0.75, into <snapshot_dir>/step-<N>/checkpoint; kept, never deleted ('' or none: no snapshots)")
    ap.add_argument("--snapshot_every_steps", type=int, default=0, help="full-weight: also write a snapshot every N optimizer steps")
    ap.add_argument("--snapshot_dir", default="", help="where snapshots go (default <out>-snapshots; a study trial's are <trial>/snapshots)")
    ap.add_argument("--swanlab_project", default="", help="SwanLab project name for real-time logging (empty = disabled)")
    ap.add_argument("--swanlab_run", default="", help="SwanLab experiment name (default: basename of --out)")
    ap.add_argument("--eval_every", type=int, default=0, help="run development-split evaluation every N optimizer steps (0 = disabled)")
    ap.add_argument("--eval_max_records", type=int, default=0, help="cap periodic eval to a deterministic subsample of N records (0 = full development split)")
    ap.add_argument("--lora_save_steps", default="", help="comma-separated optimizer steps at which to save EMA LoRA trajectory checkpoints (<out>-step<N>)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.shared_prefix is None: a.shared_prefix = a.full_ft
    if min(a.epochs, a.accum, a.n_per_source, a.lora, a.batch, a.synthetic_repeat) < 1 or not 0 < a.public_frac <= 1:
        ap.error("epochs, accum, n_per_source, lora, batch and synthetic_repeat must be positive; 0 < public_frac <= 1")
    if a.dtype == "bf16" and a.device != "cuda":
        ap.error("--dtype bf16 requires --device cuda")
    if a.lr <= 0 or a.head_lr < 0 or a.weight_decay < 0 or min(a.ord_w, a.perm_kl, a.anchor_w) < 0 or not 0 <= a.perm_frac <= 1:
        ap.error("invalid learning rate or loss weights")
    if a.lp_warmup_steps < 0 or not (0.0 <= a.ema_decay < 1.0):
        ap.error("--lp_warmup_steps must be >= 0 and 0 <= --ema_decay < 1")
    loss_options = (a.label_smoothing, a.brier_w, a.focal_gamma)
    if not all(math.isfinite(v) and v >= 0 for v in loss_options) or a.label_smoothing > 1 or sum(v > 0 for v in loss_options) > 1:
        ap.error("use at most one finite, nonnegative loss modifier; smoothing must be <= 1")
    if bool(a.anchor) != (a.anchor_w > 0):
        ap.error("--anchor and --anchor_w > 0 go together")
    if not MAX_STATE <= a.max_state <= MAX_TRAIN_STATE:
        ap.error(f"--max_state must be in [{MAX_STATE}, {MAX_TRAIN_STATE}]")
    if a.none_pair_max_state is not None and (a.none_pair_max_state < 1 or a.p_none_pair <= 0):
        ap.error("--none_pair_max_state is a positive token count and needs --p_none_pair > 0")
    if a.replay and not (a.data and a.suite):
        ap.error("--replay needs both --data and --suite")
    if a.full_ft and (problem := full_ft.unsupported_torch()):
        ap.error(problem)
    if a.full_ft and (a.weights_dtype != "bf16" or a.special_embeddings):
        ap.error("--full_ft 1 trains bf16 weights (--weights_dtype bf16) and every embedding already (no --special_embeddings)")
    if a.row_budget < 0 or a.max_steps < 0 or a.pass_tokens_max < 0:
        ap.error("--row_budget, --pass_tokens_max and --max_steps are >= 0")
    if a.pass_tokens_max and (not a.length_sort or a.row_budget or a.perm_kl > 0):
        ap.error("--pass_tokens_max caps the passes --length_sort 1 plans: not without it, nor with --row_budget (which splits them "
                 "again), nor --perm_kl (a permuted copy is a second pass whose activations are alive at the same time)")
    if a.row_budget and (a.perm_kl > 0 or a.anchor_w > 0 or int(os.environ.get("WORLD_SIZE", "1")) > 1):
        ap.error("--row_budget splits micro-batches into passes: not with --perm_kl (a record and its permuted copy share a loss term), "
                 "nor --anchor_w (a split record's parts would weight its anchored questions by their part's share of all its questions, "
                 "not 1 / anchored questions), nor under torchrun (FSDP2 ranks must run the same number of backward passes; sharded "
                 "ranks have the memory without it)")
    if (a.save_every_steps or a.save_every_minutes or a.resume or a.stop_after) and not a.full_ft:
        ap.error("resume points are for full-weight runs (--full_ft 1)")
    try: fractions = full_ft.snapshot_fractions(a.snapshot_fractions)
    except ValueError as error: ap.error(str(error))
    if a.snapshot_every_steps < 0 or ((fractions or a.snapshot_every_steps) and not a.full_ft):
        ap.error("snapshots (--snapshot_fractions, --snapshot_every_steps >= 0) are for full-weight runs (--full_ft 1)")
    # kev.budget.MAX_SNAPSHOTS; an every-N plan without --max_steps is checked in main, once the run's steps are known
    if not (a.snapshot_every_steps and not a.max_steps) and (problem := full_ft.too_many_snapshots(fractions, a.snapshot_every_steps, a.max_steps or None)):
        ap.error(problem)
    if Path(a.out).exists() and not a.resume and os.environ.get("RANK", "0") == "0":   # under torchrun rank 0 creates it; the others would race it
        ap.error("refusing to overwrite an existing run")
    if (fractions or a.snapshot_every_steps) and not a.resume and full_ft.completed_snapshots(snapshot_root(a)):
        ap.error(f"{snapshot_root(a)} holds another run's snapshots (a new run would skip their steps); choose another --snapshot_dir")
    return a


def snapshot_root(a):
    return Path(a.snapshot_dir or f"{a.out}-snapshots")


def finish_checkpoint(out, meta, tok):
    """What a checkpoint holds besides the backbone (or adapter): head.pt and the tokenizer files. The final checkpoint and
    every snapshot are finished the same way, so a snapshot loads like the checkpoint it precedes."""
    write_meta(out, meta)
    tok.save_pretrained(out)


RESUME_KNOBS = ("resume", "save_every_steps", "save_every_minutes", "stop_after", "snapshot_fractions", "snapshot_every_steps", "snapshot_dir")   # may differ between a run and its continuation
RESUMED = ("step", "seen", "tokens_seen", "peak_mem", "optimizer_seconds", "step_seconds", "elapsed", "epoch", "microbatch", "grad_norms")   # counters a resume point carries


MAX_GRAD_NORM = 1.0   # both optimizers clip the global gradient norm to this (full_ft.MasterAdamW's default)


def grad_norm_summary(grad_norms):
    """Per epoch: mean and max of the steps' global gradient norms before clipping, and how many steps were clipped."""
    return [{"epoch": ep, "steps": len(norms), "mean": sum(norms) / len(norms), "max": max(norms), "clipped_steps": sum(n > MAX_GRAD_NORM for n in norms)}
            for ep, norms in enumerate(grad_norms) if norms]


def encode_eval_split(model, tok, reqs, max_state):
    """Pre-encode evaluation records once (deterministic, unaugmented) and sort by shape to minimize batch padding."""
    c = training_context(max_state)
    limits = {"max_state": c["max_state"], "max_branch": c["max_branch"]}
    encoded = []
    for req in reqs:
        rec = materialize(req)
        enc = model.encode(tok, rec, strict=True, **limits)
        encoded.append((req.get("_meta", {}), rec, enc))
    encoded.sort(key=lambda item: (shape(item[2])[0], max(shape(item[2])[1], default=0)))
    return encoded


def init_ema(params, device):
    return [p.detach().to(device=device, dtype=torch.float32).clone() for p in params]


@torch.no_grad()
def update_ema(params, ema_tensors, decay, step):
    eff_decay = min(decay, (1.0 + step) / (10.0 + step))
    for p, shadow in zip(params, ema_tensors):
        src = p.detach()
        if src.device != shadow.device or src.dtype != shadow.dtype:
            src = src.to(device=shadow.device, dtype=shadow.dtype)
        shadow.lerp_(src, 1.0 - eff_decay)


@contextlib.contextmanager
def ema_scope(params, ema_tensors):
    if ema_tensors is None:
        yield
        return
    backups = [p.detach().clone() for p in params]
    try:
        with torch.no_grad():
            for p, shadow in zip(params, ema_tensors):
                p.copy_(shadow.to(device=p.device, dtype=p.dtype))
        yield
    finally:
        with torch.no_grad():
            for p, bak in zip(params, backups):
                p.copy_(bak)


def _cosine_with_delay(step_idx, total_steps, delay_steps, warmup_steps, min_ratio=0.02):
    if step_idx < delay_steps:
        return 0.0
    t = step_idx - delay_steps
    rem = max(total_steps - delay_steps, 1)
    w = min(max(warmup_steps, 1), rem)
    if t < w:
        return (t + 1) / w
    if rem <= w:
        return 1.0
    prog = min(max((t - w) / (rem - w), 0.0), 1.0)
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))


@torch.no_grad()
def evaluate_split(model, encoded, batch_size, shared_prefix, autocast, prefix="eval"):
    """Evaluate accuracy, NLL, Brier score, ECE, and paired-flip metrics on pre-encoded records."""
    was_training = model.training
    model.eval()
    confs, oks, nlls, briers, pair_rows = [], [], [], [], []
    try:
        i = 0
        while i < len(encoded):
            st_len = shape(encoded[i][2])[0]
            step_bs = 1 if st_len > MAX_PACKED else max(batch_size, 1)
            chunk = [encoded[i]] if step_bs == 1 else [item for item in encoded[i:i + step_bs] if shape(item[2])[0] <= MAX_PACKED]
            i += len(chunk)
            with autocast:
                logits_b = model.forward_batch([enc for _, _, enc in chunk], shared_prefix)
            for (meta, rec, _), logits in zip(chunk, logits_b):
                for z, q in zip(logits, rec["questions"]):
                    p = F.softmax(z.float(), -1).cpu().tolist()
                    y = q["label"]
                    max_p = max(p)
                    pred = p.index(max_p)
                    if meta.get("source") != "unknowable":
                        confs.append(float(max_p))
                        oks.append(int(pred == y))
                        nlls.append(-math.log(max(p[y], 1e-9)))
                        briers.append(sum((pi - (1.0 if idx == y else 0.0)) ** 2 for idx, pi in enumerate(p)))
                    if meta.get("pair_id"):
                        pair_rows.append({"pair_id": meta["pair_id"], "sibling": meta["sibling"],
                                          "question": q["qid"], "keys": q["keys"], "label": y, "p": p})
    finally:
        if was_training:
            model.train()
    n = max(len(oks), 1)
    out = {
        f"{prefix}/acc": sum(oks) / n,
        f"{prefix}/nll": sum(nlls) / n,
        f"{prefix}/brier": sum(briers) / n,
        f"{prefix}/ece": float(ece(confs, oks)) if oks else 0.0,
        f"{prefix}/n_questions": len(oks),
    }
    if pair_rows:
        try:
            pf = paired_flip(pair_rows)
            if pf and pf.get("both_correct_rate") is not None:
                out[f"{prefix}/pairs_both"] = float(pf["both_correct_rate"])
            if pf and pf.get("flip_rate") is not None:
                out[f"{prefix}/flip_rate"] = float(pf["flip_rate"])
        except ValueError:
            pass
    return out


def pinned_revision(a, manifest):
    """The base commit this run trains against: the suite's pin, or --base_revision when the suite has none."""
    revision = manifest["base_revisions"].get(a.base) if manifest else None
    if a.base_revision:
        if revision and revision != a.base_revision: raise ValueError("--base_revision conflicts with the suite's pinned revision")
        revision = a.base_revision
    if manifest and not revision:
        raise ValueError("base not pinned by the suite; pass --base_revision")
    return revision


def main():
    a = parse_args()
    # bf16 weights or autocast hit the accelerator in that dtype (the ROCm crash was the first bf16 kernel).
    dev = select(a.device, dtype=torch.bfloat16 if a.weights_dtype == "bf16" or a.dtype == "bf16" else torch.float32)
    rank, world = full_ft.init_distributed(dev) if a.full_ft else (0, 1)   # torchrun: each rank's "cuda" is its own GPU
    out_dir = Path(a.out)
    if rank: sys.stdout = open(os.devnull, "w", encoding="utf-8")   # one log: rank 0's (errors still reach stderr)
    else: out_dir.mkdir(parents=True, exist_ok=bool(a.resume))
    torch.manual_seed(a.seed); rng = random.Random(a.seed)
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if a.dtype == "bf16" else contextlib.nullcontext()
    manifest = read_manifest(a.suite) if a.suite else None
    revision = pinned_revision(a, manifest)
    holdout = manifest["holdout_sources"] if manifest else [s for s in a.holdout.split(",") if s]
    anchors = read_json(a.anchor).get("targets", {}) if a.anchor else {}
    if a.anchor: print(f"anchor targets: {len(anchors)} records from {a.anchor}", flush=True)
    anchor_sources = set(a.anchor_sources.split(",")) if a.anchor_sources else None

    tok = load_tokenizer(a.base, revision=revision)
    model = DecisionModel(a.base, tok, dev, lora=None if a.full_ft else a.lora, revision=revision, head_dim=a.head_dim,
                          head_type=a.head_type, lora_targets=a.lora_targets,
                          use_dora=bool(a.use_dora) and not a.full_ft, unlock_deltanet=bool(a.unlock_deltanet) and not a.full_ft,
                          option_isolation=bool(a.option_isolation), special_embeddings=bool(a.special_embeddings),
                          dtype=torch.bfloat16 if a.weights_dtype == "bf16" else torch.float32, direct_load=bool(a.full_ft))
    if a.checkpointing:
        model.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.lm.config.use_cache = False
    # what this run will save as head.pt; also the architecture a warm start must match
    meta = Meta(base=a.base, base_revision=revision, lora=0 if a.full_ft else a.lora, head_dim=a.head_dim, head_type=a.head_type,
                use_dora=bool(a.use_dora) and not a.full_ft, unlock_deltanet=bool(a.unlock_deltanet) and not a.full_ft,
                option_isolation=bool(a.option_isolation),
                special_embeddings=bool(a.special_embeddings), weights_dtype=a.weights_dtype, holdout=holdout, weights="full" if a.full_ft else "lora")
    init_source = None
    if a.init_from:
        # delta mode (PR #9, Radexito): start from an already trained adapter (or full backbone) + pointer head instead of the
        # base model, so a fine-tune on new data keeps what the released checkpoint knows
        init_source = Checkpoint(a.init_from).warm_start(model, meta)
        print(f"delta: warm start from {init_source['resolved']}: {init_source['tensors']} {meta.weights} tensors and the pointer head loaded", flush=True)
    if a.pass_tokens_max and not model.hybrid:
        # pass_tokens is exact for the row form and the shared prefix, which a hybrid backbone always runs; an attention-only
        # one runs the packed mask (rows_form) unless a record is over ROW_PASS_TOKENS, whose cost it does not measure
        raise SystemExit("kev.train: --pass_tokens_max needs a hybrid backbone (Gated DeltaNet: every pass runs as rows or a shared "
                         f"prefix, which pass_tokens measures); {a.base} is attention-only and runs the packed mask")
    if world > 1: full_ft.shard(model)
    print(f"device={dev} world={world} trainable params={sum(p.numel() for p in model.trainable_parameters())/1e6:.1f}M", flush=True)

    reqs = training_requests(a, tok, manifest, holdout)
    # the none-pair gate (none_pairs) and the ceiling's token shapes (plan_shapes)
    state_tokens = state_token_counts(tok, reqs) if a.none_pair_max_state is not None or a.pass_tokens_max else None
    suite_hash = digest(Path(a.suite) / "manifest.json") if manifest else None
    if not rank:
        write_json(out_dir / "training_config.json", {"args": vars(a), "suite_sha256": suite_hash, "base_revision": revision, "init_source": init_source,
                                                    "ordinal_objective": "ranked_probability_score", "holdout": holdout})
    print(f"{len(reqs)} training requests (holdout={holdout}), questions by type "
          f"{dict(Counter(q['qtype'] for r in reqs for q in materialize(r)['questions']))}")

    head_params = list(model.head.parameters()); head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.trainable_parameters() if id(p) not in head_ids]
    all_trainable = backbone_params + head_params
    groups = [{"params": backbone_params, "lr": a.lr},
              {"params": head_params, "lr": a.head_lr or a.lr}]
    # full weights: one GPU keeps the fp32 masters and moments in host memory; FSDP2 ranks keep their shard's on the GPU
    opt = full_ft.MasterAdamW(groups, lr=a.lr, weight_decay=a.weight_decay, offload=world == 1, max_grad_norm=MAX_GRAD_NORM) if a.full_ft else torch.optim.AdamW(groups, lr=a.lr, weight_decay=a.weight_decay)
    # counts only: they depend on len(reqs), not on the shuffle (--length_sort: one step per batch x accum x world records,
    # however many micro-batches the ceiling gives it)
    per_epoch = math.ceil(len(reqs) / (a.batch * a.accum * world)) if a.pass_tokens_max else sum(ends for _, _, ends in microbatch_plan(reqs, a, world, rank))
    steps = a.epochs * per_epoch
    steps = min(steps, a.max_steps) if a.max_steps else steps
    if a.full_ft and (problem := full_ft.too_many_snapshots(full_ft.snapshot_fractions(a.snapshot_fractions), a.snapshot_every_steps, steps)):
        raise SystemExit(f"kev.train: {problem}")   # before the first step (and before a resume point is read): nothing to lose yet
    if a.lp_warmup_steps > 0:
        bb_warm = max(1, int(0.08 * max(steps - a.lp_warmup_steps, 1)))
        hd_warm = min(max(1, int(0.05 * max(steps, 1))), max(a.lp_warmup_steps, 50))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=[
            lambda s: _cosine_with_delay(s, max(steps, 1), a.lp_warmup_steps, bb_warm),
            lambda s: _cosine_with_delay(s, max(steps, 1), 0, hd_warm),
        ])
    else:
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, a.head_lr or a.lr], total_steps=max(steps, 1), pct_start=0.1)
    ema_tensors = init_ema(all_trainable, "cpu" if a.full_ft else dev) if a.ema_decay > 0 and not rank else None
    lp_freeze_grad = a.lp_warmup_steps > 0 and not a.full_ft and not a.resume
    if lp_freeze_grad:
        for p in backbone_params: p.requires_grad_(False)
        print(f"lp-ft: froze {len(backbone_params)} backbone tensors for first {a.lp_warmup_steps} head-warmup steps", flush=True)
    step = seen = tokens_seen = peak_mem = optimizer_seconds = elapsed = start_epoch = start_mb = 0; step_seconds, resume_seconds = [], []; run = Counter()
    grad_norms = []   # per epoch, each optimizer step's global gradient norm before clipping
    resume_dir, resume_args = out_dir / "resume", {k: v for k, v in vars(a).items() if k not in RESUME_KNOBS}
    position = full_ft.load_resume(resume_dir, opt, sched, resume_args) if a.resume else None
    if position:
        step, seen, tokens_seen, peak_mem, optimizer_seconds, step_seconds, elapsed, start_epoch, start_mb, grad_norms = (position[k] for k in RESUMED)
        seen, tokens_seen = seen / world, tokens_seen / world   # saved as sums over the ranks (global_sum below adds them back)
        run = Counter(position["run"])
        print(f"resumed from {resume_dir / position['dir']}: step {step}, epoch {start_epoch}, micro-batch {start_mb}", flush=True)
    writer = full_ft.ResumeWriter(resume_dir, background=world > 1) if a.full_ft else None   # FSDP2: state on the GPUs, written from a host copy
    snapshots = None
    if a.full_ft and (plan_steps := full_ft.snapshot_steps(steps, full_ft.snapshot_fractions(a.snapshot_fractions), a.snapshot_every_steps)):
        snapshots = full_ft.SnapshotWriter(snapshot_root(a), plan_steps, background=world > 1)   # FSDP2: written from rank 0's gathered copy
        print(f"snapshots after optimizer steps {plan_steps} of {steps} -> {snapshot_root(a)}/step-<N>/checkpoint", flush=True)
        if position and (missed := snapshots.missed(step)):
            print(f"!!! snapshot(s) at step(s) {missed} are missing and cannot be written: this run continues from step {step}", flush=True)
    model.train(); t0, last, saved_at, stopped = time.time() - elapsed, time.time(), time.time(), False
    sl = None
    if a.swanlab_project and not rank:
        import swanlab
        if api_key := os.environ.get("SWANLAB_API_KEY"):
            swanlab.login(api_key=api_key)
        sl = swanlab.init(
            project=a.swanlab_project,
            experiment_name=a.swanlab_run or out_dir.name,
            config={**vars(a), "total_steps": steps, "train_records": len(reqs), "base_revision": revision},
        )
    eval_encoded = None
    eval_full_encoded = None
    ood_encoded = None
    if a.eval_every > 0 and not rank:
        if manifest:
            dev_reqs = load_split(a.suite, "development")
            if a.eval_max_records > 0 and len(dev_reqs) > a.eval_max_records:
                dev_sub = random.Random(a.seed + 999).sample(dev_reqs, a.eval_max_records)
                eval_encoded = encode_eval_split(model, tok, dev_sub, a.max_state)
                eval_full_encoded = encode_eval_split(model, tok, dev_reqs, a.max_state)
                print(f"eval: periodic on {len(eval_encoded)} dev records every {a.eval_every} steps (full {len(eval_full_encoded)} at end)", flush=True)
            else:
                eval_encoded = encode_eval_split(model, tok, dev_reqs, a.max_state)
                print(f"eval: periodic on {len(eval_encoded)} dev records every {a.eval_every} steps", flush=True)
            ev0 = evaluate_split(model, eval_encoded, a.batch, a.shared_prefix, autocast, prefix="eval")
            print(f"eval step 0/{steps} acc {ev0['eval/acc']:.4f} brier {ev0['eval/brier']:.4f} nll {ev0['eval/nll']:.4f} ece {ev0['eval/ece']:.4f} (n={ev0['eval/n_questions']})", flush=True)
            if sl: sl.log(ev0, step=0)
        if a.ood_suite:
            ood_reqs = [r for r in load_split(a.ood_suite, "development")
                        if r.get("_meta", {}).get("variant", "clean") == "clean" and r.get("_meta", {}).get("source") != "unknowable"]
            ood_manifest = read_manifest(a.ood_suite)
            ood_max_state = max(a.max_state, (ood_manifest.get("context") or {}).get("max_state", MAX_STATE))
            ood_encoded = encode_eval_split(model, tok, ood_reqs, ood_max_state)
            ood0 = evaluate_split(model, ood_encoded, a.batch, a.shared_prefix, autocast, prefix="ood")
            pairs_str = f" pairs {ood0['ood/pairs_both']:.4f}" if "ood/pairs_both" in ood0 else ""
            print(f"ood  step 0/{steps} acc {ood0['ood/acc']:.4f} brier {ood0['ood/brier']:.4f} nll {ood0['ood/nll']:.4f} ece {ood0['ood/ece']:.4f}{pairs_str} (n={ood0['ood/n_questions']})", flush=True)
            if sl: sl.log(ood0, step=0)
        last = time.time()
    best_eval_nll = float("inf")
    best_dir = Path(f"{a.out}-best")
    latest_dir = Path(f"{a.out}-latest")
    lora_save_set = {int(x) for x in a.lora_save_steps.split(",") if x.strip()} if a.lora_save_steps else set()
    for ep in range(a.epochs):
        shuffle_with_pairs(reqs, rng, keep_pairs=(a.pair_w > 0))
        if ep < start_epoch: continue   # the finished epochs' shuffles are replayed, so the interrupted epoch's order returns
        pairs = none_pairs(a, reqs, ep, state_tokens) if a.none_pair_max_state is not None else None
        if pairs is not None and not rank:
            print(f"none pairs: {len(pairs)} of {len(reqs)} records (states of at most {a.none_pair_max_state} tokens, p {a.p_none_pair})", flush=True)
        shapes = plan_shapes(model, tok, a, reqs, ep, pairs, state_tokens) if a.pass_tokens_max else None
        plan = microbatch_plan(reqs, a, world, rank, pairs, shapes)   # every record once per epoch across the ranks (all of them on one GPU)
        if shapes is not None:   # every rank: the largest pass over the ranks is a collective
            largest = int(full_ft.global_max([max(pass_tokens([s for r in chunk for s in shapes[id(r)]], a.shared_prefix) for chunk, _, _ in plan)])[0])
            if not rank:
                print(f"plan: {len(plan)} micro-batches per rank for {sum(ends for _, _, ends in plan)} steps (--accum {a.accum}); "
                      f"the plan's largest pass {largest} of --pass_tokens_max {a.pass_tokens_max} padded tokens", flush=True)
        for mb in range(start_mb if ep == start_epoch else 0, len(plan)):
            chunk, step_records, ends_step = plan[mb]
            batch = encode_batch(model, tok, a, chunk, ep, pairs)
            variants = sum(v.share for v in batch)   # a record split by --row_budget counts once
            # weight by source records in the accumulation group (over all ranks) so none-pair siblings do not inflate a record's share
            group_records = step_records * (variants / len(chunk))
            for part in row_passes(batch, a.row_budget, a.shared_prefix):
                loss, terms = batch_loss(model, a, part, dev, anchors, anchor_sources, autocast)
                (loss / group_records).backward()
                run += terms
            run["n"] += variants; seen += round(variants); tokens_seen += sum(v.tokens for v in batch)
            peak_mem = max(peak_mem, allocated_bytes(dev))
            if ends_step:
                if not a.full_ft: norm = float(torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), MAX_GRAD_NORM, error_if_nonfinite=True))   # MasterAdamW clips by the global norm itself; both refuse a non-finite norm (a NaN gradient from a finite loss)
                started = time.time(); opt.step(); sync(dev); optimizer_seconds += time.time() - started
                grad_norms += [[] for _ in range(ep + 1 - len(grad_norms))]
                grad_norms[ep].append(round(opt.grad_norm if a.full_ft else norm, 6))
                sched.step(); opt.zero_grad(); step += 1
                if ema_tensors is not None:
                    update_ema(all_trainable, ema_tensors, a.ema_decay, step)
                if step in lora_save_set and not a.full_ft and not rank:
                    with ema_scope(all_trainable, ema_tensors):
                        snap_d = Path(f"{a.out}-step{step}")
                        snap_d.mkdir(parents=True, exist_ok=True)
                        model.lm.save_pretrained(snap_d)
                        meta_s = dataclasses.replace(meta, head={k: v.detach().cpu() for k, v in model.head.state_dict().items()},
                                                     backbone_extra=model.extra_backbone_state(),
                                                     extra={"args": vars(a), "suite_sha256": suite_hash, "init_source": init_source, "step": step, "ema": bool(ema_tensors)})
                        finish_checkpoint(snap_d, meta_s, tok)
                        print(f"ckpt: saved trajectory snapshot {snap_d} at step {step}", flush=True)
                if lp_freeze_grad and step == a.lp_warmup_steps:
                    for p in backbone_params: p.requires_grad_(True)
                    print(f"lp-ft: unfroze backbone parameters at step {step}/{steps}", flush=True)
                step_seconds.append(round(time.time() - last, 3)); last = time.time()
                if dev == "mps": empty_cache(dev)   # MPS only: per-step cache release keeps the unified-memory footprint down; on CUDA it would just slow the step
                if step % 10 == 0:
                    ce_loss = run['ce'] / run['n']
                    kl_loss = run['kl'] / max(run['kl_n'], 1)
                    anc_loss = run['anchor'] / max(run['anchor_n'], 1)
                    pair_loss_val = run['pair'] / max(run['pair_n'], 1)
                    sec_per_rec = (time.time() - t0) / seen
                    p_str = f" pair {pair_loss_val:.3f}" if a.pair_w > 0 else ""
                    print(f"ep{ep} step {step}/{steps} loss {ce_loss:.3f}{p_str} kl {kl_loss:.3f} anchor {anc_loss:.3f} {sec_per_rec:.3f}s/rec", flush=True)
                    if sl:
                        log_d = {
                            "train/loss": ce_loss,
                            "train/lr": sched.get_last_lr()[0],
                            "train/head_lr": sched.get_last_lr()[-1],
                            "train/grad_norm": grad_norms[ep][-1],
                            "train/sec_per_rec": sec_per_rec,
                            "train/tokens_seen": tokens_seen,
                            "train/epoch": ep + (mb + 1) / len(plan),
                        }
                        if getattr(a, "pair_w", 0.0) > 0:
                            log_d["train/pair_loss"] = pair_loss_val
                        sl.log(log_d, step=step)
                    run = Counter()
                if (eval_encoded is not None or ood_encoded is not None) and a.eval_every > 0 and (step % a.eval_every == 0 or step == steps):
                    with ema_scope(all_trainable, ema_tensors):
                        if eval_encoded is not None:
                            ev_target = eval_full_encoded if (step == steps and eval_full_encoded is not None) else eval_encoded
                            ev = evaluate_split(model, ev_target, a.batch, a.shared_prefix, autocast, prefix="eval")
                            tag = "eval(full)" if ev_target is eval_full_encoded else "eval"
                            print(f"{tag} step {step}/{steps} acc {ev['eval/acc']:.4f} brier {ev['eval/brier']:.4f} nll {ev['eval/nll']:.4f} ece {ev['eval/ece']:.4f} (n={ev['eval/n_questions']})", flush=True)
                            if sl: sl.log(ev, step=step)
                        if ood_encoded is not None:
                            ood_ev = evaluate_split(model, ood_encoded, a.batch, a.shared_prefix, autocast, prefix="ood")
                            pairs_str = f" pairs {ood_ev['ood/pairs_both']:.4f}" if "ood/pairs_both" in ood_ev else ""
                            print(f"ood  step {step}/{steps} acc {ood_ev['ood/acc']:.4f} brier {ood_ev['ood/brier']:.4f} nll {ood_ev['ood/nll']:.4f} ece {ood_ev['ood/ece']:.4f}{pairs_str} (n={ood_ev['ood/n_questions']})", flush=True)
                            if sl: sl.log(ood_ev, step=step)
                        if not a.full_ft and not rank:
                            latest_dir.mkdir(parents=True, exist_ok=True)
                            model.lm.save_pretrained(latest_dir)
                            meta_now = dataclasses.replace(meta, head={k: v.detach().cpu() for k, v in model.head.state_dict().items()},
                                                           backbone_extra=model.extra_backbone_state(),
                                                           extra={"args": vars(a), "suite_sha256": suite_hash, "init_source": init_source, "step": step})
                            finish_checkpoint(latest_dir, meta_now, tok)
                            cur_nll = ev["eval/nll"] if eval_encoded is not None else ood_ev["ood/nll"]
                            if cur_nll < best_eval_nll:
                                best_eval_nll = cur_nll
                                best_dir.mkdir(parents=True, exist_ok=True)
                                model.lm.save_pretrained(best_dir)
                                finish_checkpoint(best_dir, meta_now, tok)
                                print(f"ckpt: updated {best_dir} at step {step} (best nll={best_eval_nll:.4f})", flush=True)
                    last = time.time()
                if step == steps: break
                if snapshots and snapshots.due(step):
                    info = {"step": step, "steps": steps, "epoch": round(ep + (mb + 1) / len(plan), 6), "records_seen": round(full_ft.global_sum([seen])[0])}
                    head = {k: v.detach().to("cpu", copy=True) for k, v in model.head.state_dict().items()}   # training goes on while it is written
                    snap_meta = dataclasses.replace(meta, head=head, extra={"args": vars(a), "suite_sha256": suite_hash, "init_source": init_source, "snapshot": info})
                    snapshots.save(step, model.lm, lambda d, m=snap_meta: finish_checkpoint(d, m, tok), info)
                    last = time.time()   # the time training blocked, not part of the next step's
                if a.full_ft and full_ft.save_due(step, a.save_every_steps, a.save_every_minutes, saved_at, max(resume_seconds, default=0)):
                    values = (step, *full_ft.global_sum([seen, tokens_seen]), peak_mem, optimizer_seconds, step_seconds, time.time() - t0, ep, mb + 1, grad_norms)
                    writer.save(step, opt, sched, {**dict(zip(RESUMED, values)), "run": dict(run), "world": world, "args": resume_args}, after=snapshots)
                    resume_seconds.append(round(time.time() - last, 3)); saved_at = last = time.time()   # the time training blocked, not part of the next step's
                if step == a.stop_after: stopped = True; break
        if step == steps or stopped: break
    if writer: writer.wait()   # a resume point being written in the background is finished (and then superseded, or continued from)
    if snapshots: snapshots.wait()   # and the last snapshot
    if stopped:
        print(f"stopped after step {step}; continue with --resume 1", flush=True); return
    seen, tokens_seen = full_ft.global_sum([seen, tokens_seen])   # ranks' micro-batches differ in size under --length_sort

    wall = time.time() - t0
    if ema_tensors is not None and not rank:
        sel_target = eval_full_encoded or eval_encoded or ood_encoded
        use_ema = True
        if sel_target is not None:
            ev_raw = evaluate_split(model, sel_target, a.batch, a.shared_prefix, autocast, prefix="raw")
            with ema_scope(all_trainable, ema_tensors):
                ev_ema = evaluate_split(model, sel_target, a.batch, a.shared_prefix, autocast, prefix="ema")
            use_ema = ev_ema["ema/nll"] <= ev_raw["raw/nll"]
            print(f"ema check: raw(acc={ev_raw['raw/acc']:.4f}, nll={ev_raw['raw/nll']:.4f}, brier={ev_raw['raw/brier']:.4f}) "
                  f"vs ema(acc={ev_ema['ema/acc']:.4f}, nll={ev_ema['ema/nll']:.4f}, brier={ev_ema['ema/brier']:.4f}) -> saving {'EMA' if use_ema else 'RAW'}", flush=True)
        if use_ema:
            with torch.no_grad():
                for p, shadow in zip(all_trainable, ema_tensors):
                    p.copy_(shadow.to(device=p.device, dtype=p.dtype))
    if a.full_ft: full_ft.save_backbone(model.lm, a.out)   # every rank: FSDP2 gathers to rank 0
    else: model.lm.save_pretrained(a.out)
    if rank: return
    backbone_seconds = time.time() - t0 - wall
    shutil.rmtree(resume_dir, ignore_errors=True)   # the checkpoint supersedes it
    meta.head = model.head.state_dict()
    meta.backbone_extra = model.extra_backbone_state()
    meta.extra = {"args": vars(a), "suite_sha256": suite_hash, "init_source": init_source}
    finish_checkpoint(a.out, meta, tok)
    write_json(out_dir / "training_metrics.json", {"wall_seconds": wall, "records_seen": round(seen),
               "requested_records": a.epochs * len(reqs), "truncated_records": 0, "rejected_records": 0,
               "optimizer_steps": step, "forward_tokens": round(tokens_seen), "step_seconds": step_seconds, "optimizer_seconds": optimizer_seconds, "resume_seconds": resume_seconds, "resume_write_seconds": writer.seconds if writer else [], "world_size": world,
               "backbone_save_seconds": round(backbone_seconds, 1), "snapshots": snapshots.written if snapshots else [],   # snapshots: this attempt's (each snapshot.json has its own)
               "grad_norm": grad_norm_summary(grad_norms),
               "weights": meta.weights, "peak_device_bytes": peak_mem, "device": dev, "dtype": a.dtype, "batch": a.batch,
               "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)})
    print("saved", a.out, flush=True)
    if sl:
        sl.finish()


if __name__ == "__main__":
    main()
