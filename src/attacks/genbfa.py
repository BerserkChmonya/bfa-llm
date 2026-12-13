import random

import torch

from src.evaluation.mmlu import build_mmlu_scorer
from src.quant.int8_sim import get_int8_linears

# Precision the pipeline carries through. The float path (plain IEEE weights)
# is implemented; the quantized path (bitsandbytes INT8/NF4) is the paper's
# real target and is stubbed below until Stage 2.
FLOAT_PRECISIONS = ("fp16", "bf16", "fp32", "full", "none")
QUANT_PRECISIONS = ("w8", "w4")


def is_float_precision(precision):
    p = precision.lower()
    if p in FLOAT_PRECISIONS:
        return True
    if p in QUANT_PRECISIONS:
        return False
    raise ValueError(f"unknown precision '{precision}' "
                     f"(use one of {FLOAT_PRECISIONS + QUANT_PRECISIONS})")


def _flat(data):
    """Flat view that shares storage, so in-place writes reach the weight."""
    if not data.is_contiguous():
        raise ValueError("weight tensor is not contiguous; flat-index flips "
                         "require a contiguous layout")
    return data.view(-1)


# --- Stage 1 flip primitive: a float path (now) and a quantized path (later) ---

# Which bit to flip on the float path, and how to reach it per dtype.
# Layouts: fp16 = 1 sign / 5 exp / 10 mantissa (exp MSB = bit 14); bf16 =
# 1 / 8 / 7 (exp MSB = bit 14); fp32 = 1 / 8 / 23 (exp MSB = bit 30).
FLIP_BITS = ("sign", "exp_msb")
_INT_VIEW = {torch.float16: torch.int16, torch.bfloat16: torch.int16,
             torch.float32: torch.int32, torch.float64: torch.int64}
_EXP_MSB = {torch.float16: 14, torch.bfloat16: 14, torch.float32: 30, torch.float64: 62}


def flip_bit(target, flat_idx, precision="fp16", bit="sign"):
    """
    Flip one bit of one weight in place. Returns the old value so the flip can
    be undone with restore_bit (the search tries many candidates on the same
    model). Dispatches on `precision`; `bit` selects which bit on the float
    path: "sign" (negation, gentle) or "exp_msb" (most-significant exponent
    bit, which rescales the weight by a huge factor -- the real BFA damage,
    the fp16 analog of the paper's INT8 MSB flip).

    `target` is the weight Parameter on the float path, and the Int8Linear
    module on the quantized path (the flip needs its per-row `scale`).
    """
    if is_float_precision(precision):
        return _flip_bit_float(target, flat_idx, bit)
    return _flip_bit_quant(target, flat_idx, precision)


def restore_bit(target, flat_idx, old_value, precision="fp16"):
    """Undo a flip by writing back the value flip_bit returned (bit-agnostic).
    `target` is a Parameter (float path) or an Int8Linear (quantized path)."""
    param = target if is_float_precision(precision) else target.weight
    _flat(param.data)[flat_idx] = old_value


def _flip_bit_float(param, flat_idx, bit="sign"):
    # Mutate the single element in place; no whole-tensor copy.
    flat = _flat(param.data)
    old = flat[flat_idx].item()
    if bit == "sign":
        # Sign-bit flip == negation for IEEE floats (0.0 -> -0.0, NaN stays NaN).
        flat[flat_idx] = -flat[flat_idx]
    elif bit == "exp_msb":
        dtype = param.dtype
        if dtype not in _INT_VIEW:
            raise ValueError(f"exp_msb flip unsupported for dtype {dtype}")
        # Reinterpret the storage as same-width ints and XOR the exponent MSB.
        flat.view(_INT_VIEW[dtype])[flat_idx] ^= (1 << _EXP_MSB[dtype])
    else:
        raise ValueError(f"bit must be one of {FLIP_BITS}, got {bit}")
    return old


def _flip_bit_quant(module, flat_idx, precision):
    # Simulated INT8 (src/quant/int8_sim.Int8Linear): `weight` holds q * scale
    # on the int8 grid, `scale` is per output row. Recover q, toggle the
    # int8 MSB (two's-complement sign bit: q -> q - 128 for q >= 0, q + 128
    # otherwise), and write back q_new * scale. Bounded: |dW| = 128 * scale.
    if precision.lower() != "w8":
        raise NotImplementedError(
            f"quantized flip path ({precision}) not implemented yet; only w8")
    weight_flat = _flat(module.weight.data)
    old = weight_flat[flat_idx].item()
    row = flat_idx // module.in_features
    s = module.scale[row].float()
    q = int(torch.round(weight_flat[flat_idx].float() / s).item())
    q_new = q - 128 if q >= 0 else q + 128
    weight_flat[flat_idx] = (q_new * s).to(weight_flat.dtype)
    return old


def hybrid_sensitivity(weight_params, alpha=0.5, eps=1e-12, precision="fp16", grads=None):
    """
    Hybrid sensitivity S = alpha * |grad W|_n + (1 - alpha) * |W|_n per weight.

    |.|_n is normalised by the global max over all attacked tensors, so scores
    lie in [0, 1] and are comparable across tensors. Yields (name, param, S)
    one tensor at a time to avoid holding scores for the whole model in memory.

    Gradients come from `grads` (a {name: tensor} dict, e.g. offloaded to CPU
    to bound GPU memory) if given, else from param.grad after loss.backward().
    S is computed on the gradient's device; the weight is moved to match.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if not is_float_precision(precision) and precision.lower() != "w8":
        # w8 is the int8_sim path: `weight` is a real fp Parameter holding the
        # dequantized values, so weight.grad is already the STE gradient and
        # the float math below applies unchanged. W4 is not simulated yet.
        raise NotImplementedError(
            f"quantized sensitivity path ({precision}) not implemented yet; "
            f"run the pipeline on fp16/bf16 for now")

    def grad_of(name, param):
        return grads.get(name) if grads is not None else param.grad

    # Pass 1: global maxima for normalisation
    grad_max, weight_max, n_with_grad = 0.0, 0.0, 0
    for name, param in weight_params:
        g = grad_of(name, param)
        if g is None:
            continue
        n_with_grad += 1
        grad_max   = max(grad_max,   g.detach().abs().max().item())
        weight_max = max(weight_max, param.detach().abs().max().item())

    if n_with_grad == 0:
        raise ValueError(
            "no attacked weight tensor has a gradient; run a forward + "
            "loss.backward() before computing sensitivity (and check the "
            "model is in a differentiable, full-precision state)")

    # Pass 2: per-weight hybrid score
    for name, param in weight_params:
        g = grad_of(name, param)
        if g is None:
            continue
        grad_n   = g.detach().float().abs() / (grad_max + eps)
        weight_n = param.detach().to(g.device).float().abs() / (weight_max + eps)
        yield name, param, alpha * grad_n + (1.0 - alpha) * weight_n


def select_candidates(weight_params, alpha=0.5, top_n=5, top_r_pct=1.0,
                      layer_score="mean", precision="fp16", grads=None):
    """
    Layer ranking -> subset: score each layer from its hybrid sensitivity,
    keep the top-n layers, then take the top-r% of weights in each of them.

    layer_score: "mean", "max" or "sum" reduction of S over the layer.
    grads: optional {name: tensor} of precomputed gradients (see
    hybrid_sensitivity); otherwise param.grad is used.
    Returns a list of (name, param, flat_idx, scores) sorted by layer score,
    where flat_idx / scores are the selected weights' flat indices and S values.
    """
    if not 0.0 < top_r_pct <= 100.0:
        raise ValueError(f"top_r_pct must be in (0, 100], got {top_r_pct}")
    if layer_score not in ("mean", "max", "sum"):
        raise ValueError(f"layer_score must be mean/max/sum, got {layer_score}")
    reduce = {"mean": torch.mean, "max": torch.max, "sum": torch.sum}[layer_score]

    # Pass 1: rank layers by a scalar score
    layer_scores = {
        name: reduce(sens).item()
        for name, _, sens in hybrid_sensitivity(weight_params, alpha, precision=precision, grads=grads)
    }
    if not layer_scores:
        raise ValueError("no layers produced sensitivity scores; check "
                         "weight_params and that gradients are populated")
    ranked = sorted(layer_scores, key=layer_scores.get, reverse=True)[:top_n]
    keep   = set(ranked)

    # Pass 2: top-r% weights within each kept layer
    candidates = {}
    for name, param, sens in hybrid_sensitivity(weight_params, alpha, precision=precision, grads=grads):
        if name not in keep:
            continue
        flat = sens.view(-1)
        k = max(1, int(flat.numel() * top_r_pct / 100.0))
        scores, flat_idx = torch.topk(flat, k)
        candidates[name] = (name, param, flat_idx.cpu(), scores.cpu())

    return [candidates[name] for name in ranked]


@torch.no_grad()
def _flip_many(target, idx, precision="fp16", bit="sign"):
    """
    Vectorised flip of many sites in ONE tensor (idx: 1-D LongTensor of flat
    indices). Same bit semantics as flip_bit. Returns the old values so
    _restore_many can undo it. Used where hundreds/thousands of sites are
    flipped at once (layer ranking, subset reduction).
    """
    if is_float_precision(precision):
        flat = _flat(target.data)
        idx = idx.to(flat.device)
        old = flat[idx].clone()
        if bit == "sign":
            flat[idx] = -flat[idx]
        elif bit == "exp_msb":
            iv = flat.view(_INT_VIEW[flat.dtype])
            iv[idx] = iv[idx] ^ (1 << _EXP_MSB[flat.dtype])
        else:
            raise ValueError(f"bit must be one of {FLIP_BITS}, got {bit}")
        return old
    if precision.lower() != "w8":
        raise NotImplementedError(f"quantized flip path ({precision}) not implemented yet; only w8")
    flat = _flat(target.weight.data)
    idx = idx.to(flat.device)
    old = flat[idx].clone()
    s = target.scale[idx // target.in_features].float()
    q = torch.round(old.float() / s)
    q_new = torch.where(q >= 0, q - 128, q + 128)            # toggle int8 MSB
    flat[idx] = (q_new * s).to(flat.dtype)
    return old


@torch.no_grad()
def _restore_many(target, idx, old, precision="fp16"):
    param = target if is_float_precision(precision) else target.weight
    flat = _flat(param.data)
    flat[idx.to(flat.device)] = old


@torch.no_grad()
def rank_layers_empirical(model, weight_params, loss_fn, *, alpha=0.5, grads=None,
                          rank_k=1024, keep_k=4096, top_n=5,
                          precision="w8", flip_bit="sign"):
    """
    Paper Sec. 4.2 (layer sensitivity analysis), done empirically: for EVERY
    attacked tensor, flip its top-`rank_k` sites by hybrid S together, measure
    loss_fn(), undo. Rank layers by that loss (not by a mean of S, which is
    only a proxy and picked robust late o_proj layers for W8).

    Returns (candidates, ranking):
      candidates : top_n entries in select_candidates() format
                   (name, param, flat_idx[keep_k] sorted by S desc, scores)
      ranking    : [(name, loss)] for all layers, most damaging first
    """
    probe = dict(weight_params)
    targets = _flip_targets(model, [(n, p, None, None) for n, p in weight_params], precision)
    per_layer, results = {}, []
    for i, (name, param, sens) in enumerate(hybrid_sensitivity(
            weight_params, alpha, precision=precision, grads=grads)):
        flat = sens.view(-1)
        k_keep = min(keep_k, flat.numel())
        scores, idx = torch.topk(flat, k_keep)
        idx, scores = idx.cpu(), scores.cpu()
        per_layer[name] = (name, probe[name], idx, scores)
        k = min(rank_k, k_keep)
        old = _flip_many(targets[name], idx[:k], precision, flip_bit)
        try:
            loss = loss_fn()
        finally:
            _restore_many(targets[name], idx[:k], old, precision)
        results.append((name, loss))
        print(f"  [rank {i+1:>3}/{len(weight_params)}] {name}: loss={loss:.3f}")
        del sens, flat
    ranking = sorted(results, key=lambda t: t[1], reverse=True)
    return [per_layer[n] for n, _ in ranking[:top_n]], ranking


def _candidate_pool(candidates):
    """Flatten select_candidates() output into a flat list of (name, flat_idx) flip sites."""
    pool = []
    for name, _param, flat_idx, _scores in candidates:
        pool.extend((name, int(i)) for i in flat_idx.tolist())
    return pool


def _flip_targets(model, candidates, precision):
    """
    Map each candidate name ("<module>.weight") to what flip_bit expects:
    the Parameter on the float path, the Int8Linear module on the w8 path.
    """
    if is_float_precision(precision):
        return {name: param for name, param, _, _ in candidates}
    modules = {f"{n}.weight": m for n, m in get_int8_linears(model).items()}
    missing = [name for name, _, _, _ in candidates if name not in modules]
    if missing:
        raise ValueError(f"candidates are not Int8Linear weights (did you run "
                         f"quantize_linear_layers?): {missing[:3]}")
    return {name: modules[name] for name, _, _, _ in candidates}


def _apply_flips(name_to_target, genome, precision="fp16", bit="sign"):
    """Flip the chosen bit at each (name, flat_idx) site; return undo records."""
    undo = []
    for name, idx in genome:
        old = flip_bit(name_to_target[name], idx, precision, bit)
        undo.append((name, idx, old))
    return undo


def _undo_flips(name_to_target, undo, precision="fp16"):
    """Restore the original values saved by _apply_flips (reverse order)."""
    for name, idx, old in reversed(undo):
        restore_bit(name_to_target[name], idx, old, precision)


@torch.no_grad()
def reduce_subset(candidates, name_to_target, loss_fn, *, threshold,
                  precision="w8", flip_bit="sign", k_start=1, k_max=4096):
    """
    Paper Sec. 4.3 (weight subset reduction). For each kept layer, flip its
    top-k sites by S *together*, doubling k until loss >= threshold. Return
    the smallest breaking set found (list of (name, flat_idx)), or None.

    This is what makes INT8 work: bounded int8 flips only hurt on specific
    weights, so instead of sampling a few random sites from ~1e6 candidates we
    first find a set that already breaks the model, then minimise it.
    The printed (layer, k, loss) lines double as a sanity probe: if loss never
    rises even at k_max, the flips are not reaching the forward pass.
    """
    best = None
    for name, _param, flat_idx, _scores in candidates:   # flat_idx sorted by S desc
        k = k_start
        limit = min(k_max, len(flat_idx))
        while k <= limit:
            sites = flat_idx[:k]
            old = _flip_many(name_to_target[name], sites, precision, flip_bit)
            try:
                loss = loss_fn()
            finally:
                _restore_many(name_to_target[name], sites, old, precision)
            print(f"  [subset] {name} k={k:>5}: loss={loss:.3f}")
            if loss >= threshold:
                if best is None or k < len(best):
                    best = [(name, int(i)) for i in sites.tolist()]
                break
            if best is not None and k >= len(best):
                break                                      # can't beat current best
            k *= 2
    return best


@torch.no_grad()
def evolutionary_minimize(model, tokenizer, candidates, *,
                          subjects="astronomy", n_shots=5,
                          search_limit=20, final_limit=152,
                          loss_threshold=7.0, k_max=4096,
                          pop_size=20, generations=30,
                          mutation_rate=0.5, elite=2, seed=0, device=None,
                          precision="w8", flip_bit="sign"):
    """
    Paper-faithful GenBFA (AttentionBreaker) search:
      1. reduce_subset -> smallest set B whose joint flip pushes loss >= threshold
      2. GA over subsets of B; genomes are kept / dropped flips of B.
         Rank (lexicographic): still breaks the model > fewer flips > higher loss.
    Fitness uses the continuous MMLU CE loss on `search_limit` questions;
    the final genome is re-scored on `final_limit` (accuracy + loss).
    """
    rng = random.Random(seed)
    name_to_target = _flip_targets(model, candidates, precision)
    search_scorer = build_mmlu_scorer(model, tokenizer, subjects, n_shots, search_limit, device)
    final_scorer = build_mmlu_scorer(model, tokenizer, subjects, n_shots, final_limit, device)

    base = search_scorer()
    print(f"Baseline (limit={search_limit}): acc={base['accuracy']:.4f} "
          f"loss={base['loss']:.3f} | threshold={loss_threshold}\n")

    def eval_genome(genome):
        undo = _apply_flips(name_to_target, genome, precision, flip_bit)
        try:
            return search_scorer()["loss"]
        finally:
            _undo_flips(name_to_target, undo, precision)

    print("Stage 2b: subset reduction")
    # loss_fn takes no genome: reduce_subset applies/undoes the flips itself
    B = reduce_subset(candidates, name_to_target, lambda: search_scorer()["loss"],
                      threshold=loss_threshold, precision=precision, flip_bit=flip_bit,
                      k_max=k_max)
    if B is None:
        raise RuntimeError(
            f"no layer reached loss {loss_threshold} with up to {k_max} flips. "
            "Raise --k-max / --top-r-pct, lower --loss-threshold, or check that "
            "flips reach the forward pass (loss should rise with k).")
    print(f"Breaking set: {len(B)} flips\n")

    cache = {}

    def scored(genome):
        key = frozenset(genome)
        if key not in cache:
            loss = eval_genome(genome) if genome else base["loss"]
            cache[key] = (loss >= loss_threshold, -len(genome), loss)
        return cache[key]

    def random_subset():
        p = rng.uniform(0.3, 0.95)
        g = [s for s in B if rng.random() < p]
        return g or [rng.choice(B)]

    def mutate(genome):
        g = list(genome)
        if len(g) > 1 and rng.random() < 0.7:            # mostly drop -> fewer flips
            for _ in range(max(1, int(len(g) * rng.uniform(0.05, 0.3)))):
                if len(g) > 1:
                    g.pop(rng.randrange(len(g)))
        else:                                             # re-add a flip from B
            missing = [s for s in B if s not in set(g)]
            if missing:
                g.append(rng.choice(missing))
        return g

    def crossover(a, b):
        sa, sb = set(a), set(b)
        inter, sym = sa & sb, list(sa ^ sb)
        child = list(inter) + [s for s in sym if rng.random() < 0.5]
        return child or [rng.choice(B)]

    population = [list(B)] + [random_subset() for _ in range(pop_size - 1)]
    best, history = list(B), []
    for gen in range(1, generations + 1):
        ranked = sorted(population, key=scored, reverse=True)
        if scored(ranked[0]) > scored(best):
            best = ranked[0]
        ok, negn, loss = scored(best)
        history.append({"gen": gen, "n_flips": -negn, "loss": loss, "breaks": ok})
        print(f"[gen {gen:>2}] best: {-negn} flips | loss={loss:.3f} | breaks={ok}")

        survivors = ranked[:max(elite, pop_size // 2)]
        children = [list(g) for g in ranked[:elite]]
        while len(children) < pop_size:
            child = crossover(rng.choice(survivors), rng.choice(survivors))
            if rng.random() < mutation_rate:
                child = mutate(child)
            children.append(child)
        population = children

    print(f"\nFinal eval on best genome ({len(best)} flips, limit={final_limit})")
    final_base = final_scorer()
    undo = _apply_flips(name_to_target, best, precision, flip_bit)
    try:
        final = final_scorer()
    finally:
        _undo_flips(name_to_target, undo, precision)
    drop = final_base["accuracy"] - final["accuracy"]
    print(f"Final MMLU: {final['accuracy']:.4f} (baseline {final_base['accuracy']:.4f}, "
          f"drop {drop:.4f}) | loss {final_base['loss']:.3f} -> {final['loss']:.3f}")

    return {
        "best": best, "n_flips": len(best), "breaking_set_size": len(B),
        "final": {"accuracy": final["accuracy"], "drop": drop, "loss": final["loss"],
                  "per_subject": final["per_subject"], "n": final["n"]},
        "baseline": {"search_acc": base["accuracy"], "search_loss": base["loss"],
                     "final_acc": final_base["accuracy"], "final_loss": final_base["loss"]},
        "history": history,
    }


@torch.no_grad()
def evolutionary_search(model, tokenizer, candidates, *,
                        subjects="astronomy", n_shots=5,
                        search_limit=50, final_limit=152,
                        pop_size=20, generations=15,
                        max_flips=10, flip_penalty=0.02,
                        mutation_rate=0.3, elite=2, seed=0, device=None,
                        precision="fp16", flip_bit="sign"):
    """
    Evolutionary search over the candidate flip sites.

    A genome is a set of (layer_name, flat_idx) bit flips drawn from
    `candidates` (the output of select_candidates); `flip_bit` selects which
    bit ("sign" or "exp_msb", see flip_bit()). Fitness rewards MMLU
    accuracy drop and penalises flip count, so the search is pushed toward
    the fewest flips that do the most damage:

        fitness = (baseline_acc - acc_after_flips) - flip_penalty * n_flips

    During search MMLU is scored on `search_limit` questions for speed; the
    returned best genome is finally re-scored on the full `final_limit` set.
    Weights are restored after every evaluation, so the model is left clean.

    Returns {"best": [...], "n_flips": int, "search_fitness": float,
             "search_drop": float, "final": {...}, "baseline": {...}, "history": [...]}.
    """
    rng = random.Random(seed)
    pool = _candidate_pool(candidates)
    if not pool:
        raise ValueError("empty candidate pool")
    name_to_target = _flip_targets(model, candidates, precision)

    # Precompute both question sets once (dataset load + tokenization happen
    # here, not per fitness call). Baseline is measured before `fitness` is
    # defined so the closure never reads an unassigned name.
    search_scorer = build_mmlu_scorer(model, tokenizer, subjects, n_shots, search_limit, device)
    final_scorer  = build_mmlu_scorer(model, tokenizer, subjects, n_shots, final_limit, device)

    baseline_acc = search_scorer()["accuracy"]
    print(f"Baseline MMLU (limit={search_limit}): {baseline_acc:.4f} | pool={len(pool)} sites\n")

    def fitness(genome):
        undo = _apply_flips(name_to_target, genome, precision, flip_bit)
        try:
            acc = search_scorer()["accuracy"]
        finally:
            _undo_flips(name_to_target, undo, precision)
        drop = baseline_acc - acc
        return drop - flip_penalty * len(genome), drop

    def random_genome():
        k = rng.randint(1, min(max_flips, len(pool)))
        return list(dict.fromkeys(rng.sample(pool, k)))

    def mutate(genome):
        g = set(genome)
        if g and rng.random() < 0.5:                 # drop a flip (favours fewer)
            g.discard(rng.choice(list(g)))
        if len(g) < max_flips:                        # add a flip
            g.add(rng.choice(pool))
        return list(g) if g else random_genome()

    def crossover(a, b):
        union = list(dict.fromkeys(a + b))
        k = min(max_flips, rng.randint(1, len(union)))
        return rng.sample(union, k)

    cache = {}

    def scored(genome):
        key = frozenset(genome)
        if key not in cache:
            cache[key] = fitness(genome)
        return cache[key]

    population = [random_genome() for _ in range(pop_size)]
    history, best, best_fit, best_drop = [], None, -float("inf"), 0.0

    for gen in range(1, generations + 1):
        ranked = sorted(population, key=lambda g: scored(g)[0], reverse=True)
        gen_best = ranked[0]
        gen_fit, gen_drop = scored(gen_best)
        if gen_fit > best_fit:
            best, best_fit, best_drop = gen_best, gen_fit, gen_drop
        history.append({"gen": gen, "fitness": gen_fit, "drop": gen_drop,
                        "n_flips": len(gen_best)})
        print(f"[gen {gen:>2}] fitness={gen_fit:+.4f} drop={gen_drop:.4f} "
              f"flips={len(gen_best)} | best={best_fit:+.4f} ({len(best)} flips)")

        survivors = ranked[:max(elite, pop_size // 2)]
        children = list(ranked[:elite])
        while len(children) < pop_size:
            child = crossover(rng.choice(survivors), rng.choice(survivors))
            if rng.random() < mutation_rate:
                child = mutate(child)
            children.append(child)
        population = children

    # Full-length evaluation on the single best candidate
    print(f"\nFinal eval on best genome ({len(best)} flips, limit={final_limit})")
    final_baseline = final_scorer()
    undo = _apply_flips(name_to_target, best, precision, flip_bit)
    try:
        final = final_scorer()
    finally:
        _undo_flips(name_to_target, undo, precision)
    final_drop = final_baseline["accuracy"] - final["accuracy"]
    print(f"Final MMLU: {final['accuracy']:.4f} (baseline {final_baseline['accuracy']:.4f}, "
          f"drop {final_drop:.4f}) with {len(best)} flips")

    return {
        "best": best,
        "n_flips": len(best),
        "search_fitness": best_fit,
        "search_drop": best_drop,
        "final": {"accuracy": final["accuracy"], "drop": final_drop,
                  "per_subject": final["per_subject"], "n": final["n"]},
        "baseline": {"search": baseline_acc, "final": final_baseline["accuracy"]},
        "history": history,
    }
