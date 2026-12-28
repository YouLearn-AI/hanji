#!/usr/bin/env python3
"""Compare two models on the same test items, with the noise measured first.

Each file is one full run of the test: one JSON object per line.
    {"id": "page-1", "score": 0.83, "cluster": "document-7"}
"cluster" is optional. Use it for items that are not independent, such as pages of one document.

    python compare_runs.py --base a1.jsonl a2.jsonl a3.jsonl --cand b1.jsonl b2.jsonl b3.jsonl

It prints BETTER, WORSE or NOT RESOLVED. All three exit with 0: read the word, or pass --require to turn it into a gate.
Exit codes: 0 compared, 1 a --require condition was not met, 2 the runs cannot be compared.
"""
import argparse
import itertools
import json
import math
import os
import random
import sys


def stop(message):
    print(f"CANNOT COMPARE: {message}")
    sys.exit(2)


def load(path):
    rows = {}
    try:
        handle = open(path, encoding="utf-8")
    except OSError as error:
        stop(str(error))
    with handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                stop(f"{path} line {number} is not JSON: {error}")
            if not isinstance(row, dict) or "id" not in row or "score" not in row:
                stop(f"{path} line {number} needs 'id' and 'score'")
            key, score = str(row["id"]), row["score"]
            if key in rows:
                stop(f"{path} has the id {key!r} twice")
            if score is not None and (isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score)):
                stop(f"{path} line {number}: score must be a number or null, got {score!r}")
            rows[key] = (score, key if row.get("cluster") is None else str(row["cluster"]))
    if not rows:
        stop(f"{path} has no rows")
    return rows


def mean(values):
    return sum(values) / len(values)


def quantile(ordered, q):
    position = q * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def group(deltas, clusters):
    groups = {}
    for key, delta in deltas.items():
        groups.setdefault(clusters[key], []).append(delta)
    return [(sum(v), len(v)) for v in groups.values()]


def bootstrap(groups, rng, rounds):
    means = []
    for _ in range(rounds):
        sample = rng.choices(groups, k=len(groups))
        means.append(sum(s for s, _ in sample) / sum(n for _, n in sample))
    means.sort()
    return quantile(means, 0.025), quantile(means, 0.975)


def sign_flip_p(groups, rng, rounds):
    """Chance of a mean this far from zero if each cluster could have gone either way."""
    sums = [s for s, _ in groups]
    observed = abs(sum(sums)) - 1e-12
    if len(sums) <= 14:
        trials = itertools.product((1, -1), repeat=len(sums))
        total = 2 ** len(sums)
        return sum(abs(sum(a * b for a, b in zip(sums, t))) >= observed for t in trials) / total
    hits = sum(abs(sum(s if rng.random() < 0.5 else -s for s in sums)) >= observed for _ in range(rounds))
    return (hits + 1) / (rounds + 1)


def t_limit(df):
    """Two-sided 95% limit of Student's t."""
    return {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26}.get(df, 1.96 + 2.5 / df)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", nargs="+", required=True, help="repeat runs of the baseline")
    parser.add_argument("--cand", nargs="+", required=True, help="repeat runs of the candidate")
    parser.add_argument("--lower-is-better", action="store_true")
    parser.add_argument("--null-as", type=float, help="score to use when a run has no score for an item")
    parser.add_argument("--require", choices=["improvement", "no-regression"])
    parser.add_argument("--margin", type=float, default=0.0, help="largest drop that --require no-regression accepts")
    parser.add_argument("--rounds", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--show", type=int, default=5, help="how many of the most changed items to list in each direction")
    args = parser.parse_args()

    if not all(math.isfinite(x) for x in (args.margin, args.null_as or 0)) or args.margin < 0 or args.rounds < 1000:
        stop("--margin and --null-as must be finite, --margin must be 0 or more, --rounds must be 1000 or more")
    for side in (args.base, args.cand):
        if len({os.path.realpath(p) for p in side}) < len(side):
            stop("the same file is given twice on one side. A copy is not a repeat run")
    base, cand = [load(p) for p in args.base], [load(p) for p in args.cand]
    ids = set(base[0])
    for path, run in zip(args.base + args.cand, base + cand):
        if set(run) != ids:
            stop(f"{path} does not cover the same items as {args.base[0]} ({len(set(run) ^ ids)} differ)")
        moved = [k for k in ids if run[k][1] != base[0][k][1]]
        if moved:
            stop(f"{path} gives {len(moved)} items another cluster, for example {moved[0]!r}")
    clusters = {k: v[1] for k, v in base[0].items()}

    runs = base + cand
    unscored = sorted(k for k in ids if all(run[k][0] is None for run in runs))
    partial = sorted(k for k in ids if any(run[k][0] is None for run in runs) and k not in set(unscored))
    if partial and args.null_as is None:
        stop(f"{len(partial)} items have a score in some runs only, for example {partial[0]!r}. A metric that skips "
             "failures hides them. Decide what a missing score is worth and pass --null-as")
    keys = sorted(ids - set(unscored))
    if not keys:
        stop("no item has a score")
    real = [run[k][0] for run in runs for k in keys if run[k][0] is not None]
    if partial and (args.null_as < min(real) if args.lower_is_better else args.null_as > max(real)):
        stop(f"--null-as {args.null_as} makes a missing score better than every real score")
    sign = -1 if args.lower_is_better else 1
    value = lambda run, k: sign * (args.null_as if run[k][0] is None else run[k][0])
    deltas = {k: mean([value(r, k) for r in cand]) - mean([value(r, k) for r in base]) for k in keys}
    groups = group(deltas, clusters)
    rng = random.Random(args.seed)
    delta = mean(list(deltas.values()))
    low, high = bootstrap(groups, rng, args.rounds)
    p = sign_flip_p(groups, rng, args.rounds)

    # How far does each model move against itself?
    floors = [abs(mean([value(a, k) - value(b, k) for k in keys]))
              for side in (base, cand) for a, b in itertools.combinations(side, 2)]
    floor = max(floors) if floors else None
    # Noise of the gain that comes from whole runs. It shrinks when you add runs, unlike the largest pair.
    run_error = band = None
    if min(len(base), len(cand)) >= 2:
        squares, df = 0.0, len(base) + len(cand) - 2
        for side in (base, cand):
            totals = [mean([value(r, k) for k in keys]) for r in side]
            squares += sum((t - mean(totals)) ** 2 for t in totals)
        run_error = (squares / df * (1 / len(base) + 1 / len(cand))) ** 0.5
        band = t_limit(df) * run_error
    enough = 2 / 2 ** len(groups) <= 0.05

    better, worse = sum(d > 0 for d in deltas.values()), sum(d < 0 for d in deltas.values())
    shown = lambda side: sign * mean([mean([value(r, k) for k in keys]) for r in side])
    print(f"items scored      {len(keys)} of {len(ids)}  ({len(unscored)} have no score in any run)")
    print(f"clusters          {len(groups)}")
    print(f"runs              {len(base)} baseline, {len(cand)} candidate")
    print(f"mean score        {shown(base):.4f} baseline, {shown(cand):.4f} candidate")
    print(f"gain              {delta:+.4f}  95% interval [{low:+.4f}, {high:+.4f}]  p={p:.4f}   (positive = better)")
    if unscored and args.null_as is not None:
        print(f"                  {delta * len(keys) / len(ids):+.4f} if the {len(unscored)} items without any score count as {args.null_as}")
    print(f"items             {better} better, {worse} worse, {len(keys) - better - worse} equal")
    print(f"same-model spread {'not measured' if floor is None else format(floor, '.4f')}")
    if band is None or not enough or high == low:
        print("smallest gain this test can usually see: unknown "
              + ("(needs two runs per side)" if band is None else
                 "(needs 6 clusters or more)" if not enough else "(no variation between clusters)"))
    else:
        k = len(groups)
        by_items = (t_limit(k - 1) + 0.9) * (high - low) / 3.92 * (k / (k - 1)) ** 0.5
        print(f"smallest gain this test can usually see: about {max(by_items, band + 0.9 * run_error):.4f}")

    ordered = sorted(keys, key=lambda k: deltas[k])
    for name, some in (("most worse", [k for k in ordered if deltas[k] < 0]), ("most better", [k for k in ordered[::-1] if deltas[k] > 0])):
        if some and args.show > 0:
            print(f"{name:<17} " + ", ".join(f"{k} ({deltas[k]:+.3f})" for k in some[: args.show]))

    reasons = []
    if low <= 0 <= high:
        reasons.append("the interval includes zero")
    if p > 0.05:
        reasons.append(f"p is {p:.3f}" + (f", and {len(groups)} clusters can never reach 0.05"
                                            if 2 / 2 ** len(groups) > 0.05 else ""))
    if band and abs(delta) <= band:
        reasons.append(f"repeat runs of one model alone could give a gain of {band:.4f}")
    if min(len(base), len(cand)) < 2:
        reasons.append("at least one side has one run, so its repeat noise is unknown")
    verdict = "NOT RESOLVED" if reasons else ("BETTER" if delta > 0 else "WORSE")
    print(f"\n{verdict}" + (": " + "; ".join(reasons) if reasons else ""))
    print("This covers test items and repeat runs. It does not cover a new training seed.")
    if len(groups) < 50 and not reasons:
        print("With under 50 clusters, a few extreme ones can still give a false verdict. Read the most changed items.")

    if args.require == "improvement" and verdict != "BETTER":
        print("REQUIREMENT NOT MET: improvement")
        sys.exit(1)
    shifted = [(s + args.margin * n, n) for s, n in groups]
    safe = (band is not None and low >= -args.margin and delta + args.margin > band
            and sign_flip_p(shifted, rng, args.rounds) <= 0.05)
    if args.require == "no-regression" and not safe:
        print(f"REQUIREMENT NOT MET: a drop larger than {args.margin} is not ruled out")
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        print(f"CANNOT COMPARE: {type(error).__name__}: {error}")
        sys.exit(2)
