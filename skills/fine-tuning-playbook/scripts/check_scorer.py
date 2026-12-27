#!/usr/bin/env python3
"""Feed a scorer answers whose rank you already know, before you trust it with a model.

The gold file has one JSON object per line. The scorer is any command that reads a gold file and a
prediction file in that same format, and prints a number (or JSON that holds one) as its last line.

    python check_scorer.py --gold gold.jsonl --field output \\
        --scorer "python my_scorer.py --gold {gold} --pred {pred}" --metric token_f1

Tests: gold against itself, half of each answer, answers moved to the wrong item, all answers empty, some answers
empty, some rows missing, an invented answer where the gold is empty, and no rows at all.
Exit codes: 0 the scorer ranked them correctly, 1 it did not, 2 the test could not run.
"""
import argparse
import json
import pathlib
import shlex
import subprocess
import sys
import tempfile


def stop(message):
    print(f"CANNOT CHECK: {message}")
    sys.exit(2)


def write(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def run(command, gold, pred, metric):
    """Return (score, problem)."""
    argv = [part.replace("{gold}", str(gold)).replace("{pred}", str(pred)) for part in shlex.split(command)]
    try:
        done = subprocess.run(argv, capture_output=True, text=True)
    except OSError as error:
        stop(f"the scorer command did not start: {error}")
    if done.returncode:
        return None, f"exit code {done.returncode}: {(done.stderr.strip() or 'no message').splitlines()[-1]}"
    lines = done.stdout.strip().splitlines()
    if not lines:
        return None, "it printed nothing"
    # The whole output, the last line, or indented JSON that starts after some progress lines.
    starts = [i for i, line in enumerate(lines) if line[:1] in ("{", "[")]
    for text in (done.stdout, lines[-1], *("\n".join(lines[i:]) for i in starts)):
        try:
            result = json.loads(text)
            break
        except json.JSONDecodeError:
            result = None
    if isinstance(result, dict) and metric in result:
        result = result[metric]
    elif isinstance(result, dict):
        for part in (metric or "").split("."):
            result = result.get(part) if isinstance(result, dict) else None
    if isinstance(result, bool) or not isinstance(result, (int, float)) or result != result:
        return None, (f"no number found for --metric {metric}" if metric else "no number found (pass --metric if it prints JSON)") \
            + f"; the last line was {lines[-1][:80]!r}"
    return float(result), None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gold", required=True)
    parser.add_argument("--scorer", required=True, help="command with {gold} and {pred}")
    parser.add_argument("--field", default="output", help="the field that holds the answer")
    parser.add_argument("--metric", help="key of the number in the scorer's JSON, for example overall.f1")
    parser.add_argument("--perfect", type=float,
                        help="the score a perfect answer must get (default 1, or 0 with --lower-is-better)")
    parser.add_argument("--lower-is-better", action="store_true")
    parser.add_argument("--least-gap", type=float, default=0.1,
                        help="empty and wrong answers must lose at least this share of a perfect score (default 0.1)")
    args = parser.parse_args()
    if args.perfect is None:
        args.perfect = 0.0 if args.lower_is_better else 1.0
    if "{gold}" not in args.scorer or "{pred}" not in args.scorer:
        stop("--scorer needs both {gold} and {pred}")

    with open(args.gold, encoding="utf-8") as handle:
        gold = [json.loads(line) for line in handle if line.strip()]
    if any(args.field not in row for row in gold):
        stop(f"a gold row has no {args.field!r} field")
    if len({json.dumps(r[args.field], sort_keys=True) for r in gold}) < 2:
        stop("the gold file needs at least two different answers")

    swap = lambda f: [{**row, args.field: f(i, row[args.field])} for i, row in enumerate(gold)]
    empty = lambda v: type(v)() if isinstance(v, (str, list, dict)) else None
    half = lambda v: dict(list(v.items())[: len(v) // 2]) if isinstance(v, dict) else \
        v[: len(v) // 2] if isinstance(v, (str, list)) else None
    # Shift by the first distance that changes at least one answer everywhere it can.
    shift = max(range(1, len(gold)), key=lambda s: (sum(
        gold[i][args.field] != gold[(i + s) % len(gold)][args.field] for i in range(len(gold))), -s))
    # Damage only every second real answer. A scorer that skips bad rows still gives these a perfect score.
    real = [i for i, row in enumerate(gold) if row[args.field] != empty(row[args.field])]
    hit = set(real[::2])
    tests = {
        "gold": swap(lambda i, v: v),
        "half": swap(lambda i, v: half(v)),
        "wrong item": swap(lambda i, v: gold[(i + shift) % len(gold)][args.field]),
        "empty": swap(lambda i, v: empty(v)),
        "some empty": swap(lambda i, v: empty(v) if i in hit else v),
        "some missing": gold[: real[len(real) // 2]],
    }
    if len(real) < len(gold):
        tests["invented"] = swap(lambda i, v: gold[real[0]][args.field] if v == empty(v) else v)
    scores, failures = {}, []
    with tempfile.TemporaryDirectory() as folder:
        gold_path, pred_path = pathlib.Path(folder, "gold.jsonl"), pathlib.Path(folder, "pred.jsonl")
        write(gold_path, gold)
        for name, rows in tests.items():
            write(pred_path, rows)
            score, problem = run(args.scorer, gold_path, pred_path, args.metric)
            if problem and name == "gold":
                stop(f"the scorer failed on a perfect answer: {problem}")
            scores[name] = score
            print(f"{name:<12} {'no score: ' + problem if problem else format(score, '.4f')}")
        write(gold_path, [])
        write(pred_path, [])
        score, problem = run(args.scorer, gold_path, pred_path, args.metric)
        print(f"{'no rows':<12} {'no score: ' + problem if problem else format(score, '.4f')}")
        if score is not None:
            failures.append(f"it gave a score of {score} to a test with no rows")

    sign = -1 if args.lower_is_better else 1
    if abs(scores["gold"] - args.perfect) > 1e-6:
        failures.append(f"a perfect answer got {scores['gold']}, not {args.perfect} (set --perfect if the scale differs)")
    for name in list(tests)[1:]:
        if scores[name] is None and name in ("wrong item", "invented"):
            failures.append(f"it gave no score to {name!r} answers, which are valid answers")
        elif scores[name] is None:
            print(f"note: the scorer refused the {name!r} answers. Check that it also counts them as failures.")
        elif name == "invented" and sign * scores[name] >= sign * scores["gold"]:
            failures.append("text invented for an empty item cost nothing. Report a second number that counts it")
        elif sign * scores[name] >= sign * scores["gold"]:
            failures.append(f"{name!r} answers scored as well as the gold")
        elif name in ("empty", "wrong item") and abs(scores["gold"] - scores[name]) < args.least_gap * max(abs(scores["gold"]), 1):
            failures.append(f"{name!r} answers lost only {abs(scores['gold'] - scores[name]):.4f} (--least-gap)")
    if None not in (scores["half"], scores["empty"]) and sign * scores["empty"] > sign * scores["half"]:
        print("note: empty answers beat half-complete answers. Check that this is what you want.")

    if "invented" not in tests:
        print("NOT CHECKED: no gold answer is empty, so nothing shows if invented text costs anything")

    print("\nA perfect self-score does not prove the gold is right: an error on both sides cancels out.")
    if failures:
        print("FAIL")
        for failure in failures:
            print(f"  - {failure}")
        sys.exit(1)
    print(f"PASS on {len(gold)} rows")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        print(f"CANNOT CHECK: {type(error).__name__}: {error}")
        sys.exit(2)
