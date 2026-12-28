#!/usr/bin/env python3
"""Check the training rows the trainer will really read: one JSON object per line.

    python check_targets.py --data train.jsonl --target-field output --prompt-field prompt \\
        --prompt-file production_prompt.txt --box-key bbox_2d --box-max 1000 \\
        --tokens-field num_tokens --max-tokens 8192

Add --old last_train.jsonl to see what changed since the file you trained on before.
Run it on the final packed file, not on an earlier stage. Every check says how many rows it covered.
Exit codes: 0 passed, 1 a check failed, 2 there was nothing to check.
"""
import argparse
import hashlib
import json
import re
import statistics
import sys

BAD_CHARS = re.compile("[\u0000-\u0008\u000b\u000c\u000e-\u001f\ufffd\u200b\u2060\ufeff\u007f-\u009f\ud800-\udfff]")


def stop(message):
    print(f"CANNOT CHECK: {message}")
    sys.exit(2)


def load(path):
    rows = []
    try:
        with open(path, encoding="utf-8-sig") as handle:
            for number, line in enumerate(handle, 1):
                if line.strip():
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        stop(f"{path}, line {number} is a {type(row).__name__}. Every line must be one JSON object")
                    rows.append(row)
    except (OSError, ValueError) as error:
        stop(f"{path}, after {len(rows)} good rows: {error}")
    return rows


def pick(row, path):
    """Read a field such as "output", or a nested one such as "messages.-1.content" in a chat row."""
    if path in row or "." not in path:
        return row.get(path)
    node = row
    for step in path.split("."):
        if isinstance(node, dict):
            node = node.get(step)
        elif isinstance(node, list) and re.fullmatch(r"-?\d+", step) and -len(node) <= int(step) < len(node):
            node = node[int(step)]
        else:
            return None
    if isinstance(node, list) and all(isinstance(part, dict) for part in node):  # [{"type": "text", "text": ...}]
        texts = [part.get("text") for part in node if part.get("type") == "text"]
        return texts[0] if len(texts) == 1 else node
    return node


def no_constant(name):
    raise ValueError(f"{name} is not valid JSON")


def parse(text):
    """Return (True, value), or (False, None) if the text is not strict JSON."""
    try:
        value = json.loads(text, parse_constant=no_constant)
        for _ in strings_in(value):  # raises RecursionError if the nesting is too deep to walk
            pass
        return True, value
    except (ValueError, RecursionError):
        return False, None


def strings_in(node):
    """Every string value and key, decoded, so that an escaped \\u200b or \\n inside a JSON target is seen."""
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        yield from node
        for child in node.values():
            yield from strings_in(child)
    elif isinstance(node, list):
        for child in node:
            yield from strings_in(child)


def holds_nothing(node):
    """True for "", null, [], {} and for containers that hold only those, such as {"blocks": []}."""
    if isinstance(node, dict):
        return all(map(holds_nothing, node.values()))
    if isinstance(node, list):
        return all(map(holds_nothing, node))
    return node is None or (isinstance(node, str) and not node.strip())


def boxes_in(node, key):
    if isinstance(node, dict):
        if key in node:
            yield node[key]
        for child in node.values():
            yield from boxes_in(child, key)
    elif isinstance(node, list):
        for child in node:
            yield from boxes_in(child, key)


def longest_run(text):
    """Longest run of one repeated piece, as (count, piece). Pieces are lines, words and table cells."""
    best = (0, "")
    cells = [c.strip() for c in text.replace("\n", "|").split("|")]
    cells = [c for c in cells if not re.fullmatch(r":?-{3,}:?", c)]  # the ruler line of a Markdown table
    for pieces in (text.split("\n"), text.split(), cells, re.split(r"</t[dh]>", text)):
        count, last = 0, None
        for piece in pieces:
            count = count + 1 if piece == last else 1
            last = piece
            if count > best[0]:
                best = (count, piece)
    return best


def compare(args, old, new, failed):
    """Show how each source changed. A lane that was "left alone" sometimes was not."""
    if not old:
        stop(f"{args.old} has no rows")

    def sources(rows):
        result = {}
        for row in rows:
            name = str(pick(row, args.lane_field)) if args.lane_field else "all rows"
            target = pick(row, args.target_field)
            text = target if isinstance(target, str) else json.dumps(target, sort_keys=True)
            result.setdefault(name, []).append((text, json.dumps(pick(row, args.prompt_field), sort_keys=True)))
        return result

    before, after = sources(old), sources(new)
    total = [sum(len(t) for rows in side.values() for t, _ in rows) or 1 for side in (before, after)]
    print(f"\nchange since {args.old}: {len(old)} rows, now {len(new)}")
    for name in sorted(before.keys() | after.keys()):
        was, now = before.get(name, []), after.get(name, [])
        shares = [sum(len(t) for t, _ in rows) / whole for rows, whole in zip((was, now), total)]
        middle = [statistics.median(len(t) for t, _ in rows) if rows else 0 for rows in (was, now)]
        same = len({t for t, _ in was} & {t for t, _ in now})
        prompts = "same prompts" if {p for _, p in was} == {p for _, p in now} else "other prompts"
        moved = abs(shares[1] - shares[0]) > args.max_shift
        print(f"{'FAIL' if moved else 'ok':<12} {name}: {len(was)} to {len(now)} rows, {shares[0]:.1%} to {shares[1]:.1%} of target "
              f"characters, median length {middle[0]:g} to {middle[1]:g}, {same} answers unchanged, {prompts}")
        if moved:
            failed.append(f"share of {name} moved")
    if not args.lane_field:
        print("NOT CHECKED  change per source: pass --lane-field")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True)
    parser.add_argument("--target-field", default="output")
    parser.add_argument("--prompt-field", default="prompt")
    parser.add_argument("--id-field", default="id")
    parser.add_argument("--prompt-file", help="the exact prompt production sends")
    parser.add_argument("--json-target", action="store_true", help="every target must be valid JSON")
    parser.add_argument("--box-key", help="key of [x0, y0, x1, y1] boxes inside a JSON target")
    parser.add_argument("--box-max", type=float, default=1000)
    parser.add_argument("--max-tall-share", type=float, default=0.5,
                        help="fail if, on the median row, more than this share of boxes is taller than wide")
    parser.add_argument("--lane-field", help="field with the source of a row, to judge box axes per source")
    parser.add_argument("--tokens-field", help="field with the token count, image tokens included")
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--max-run", type=int, help="longest legitimate run of one repeated line, word or cell")
    parser.add_argument("--old", help="the training file of the run you compare with")
    parser.add_argument("--max-shift", type=float, default=0.05,
                        help="with --old: fail if a source's share of target characters moves by more than this")
    parser.add_argument("--allow-no-empty", action="store_true", help="an empty answer is never correct in this task")
    args = parser.parse_args()
    if bool(args.tokens_field) != (args.max_tokens is not None):
        parser.error("--tokens-field and --max-tokens work only together")

    rows = load(args.data)
    if not rows:
        print("NOTHING TO CHECK: the file has no rows")
        sys.exit(2)
    failed = []

    def report(name, bad, covered, detail="", first=None):
        if not covered:
            print(f"NOT CHECKED  {name}: no row to check")
            failed.append(name)
            return
        status = "FAIL" if bad else "ok"
        where = f" First: {first}." if bad and first is not None else ""
        print(f"{status:<12} {name}: {bad} of {covered} rows. {detail}{where}".rstrip())
        if bad:
            failed.append(name)

    def name_of(index):
        name = rows[index].get(args.id_field)
        return ascii(name) if name is not None else f"row {index + 1}"

    def sweep(name, indexes, test, detail=""):
        indexes = list(indexes)
        bad = [i for i in indexes if test(i)]
        report(name, len(bad), len(indexes), detail, name_of(bad[0]) if bad else None)
        return bad

    everything = range(len(rows))
    targets = [pick(row, args.target_field) for row in rows]
    if all(target is None for target in targets):
        stop(f"no row has the field {args.target_field!r}. The first row has: {', '.join(rows[0])}. "
             "For chat rows, pass --target-field messages.-1.content --prompt-field messages.0.content")
    sweep("target is not a string", everything, lambda i: not isinstance(targets[i], str),
          "A list or an object may train without an error.")
    texts = {i: targets[i] for i in everything if isinstance(targets[i], str)}
    values = {i: value for i, (good, value) in ((i, parse(text)) for i, text in texts.items()) if good}
    decoded = {i: [texts[i], *strings_in(values.get(i))] for i in texts}
    sweep("invisible or broken characters", texts, lambda i: any(BAD_CHARS.search(s) for s in decoded[i]))

    prompts = [pick(row, args.prompt_field) for row in rows]
    if args.prompt_file:
        try:
            with open(args.prompt_file, encoding="utf-8", newline="") as handle:
                raw = handle.read()
        except (OSError, ValueError) as error:
            stop(f"{args.prompt_file}: {error}")
        wanted = raw[:-1] if raw.endswith("\n") else raw  # editors add one newline at the end of a file
        print(f"             production prompt: {len(wanted)} characters, "
              f"sha256 {hashlib.sha256(wanted.encode()).hexdigest()[:12]}")
        sweep("prompt differs from production", everything,
              lambda i: prompts[i] not in (wanted, raw), "One missing or extra newline counts: it changes the tokens.")
    else:
        kinds = {json.dumps(p, sort_keys=True) for p in prompts}
        print(f"NOT CHECKED  prompt against production: pass --prompt-file. The file has {len(kinds)} different prompts.")

    parsed = {}
    if args.json_target or args.box_key:
        parsed = values
        sweep("target is not valid JSON", texts, lambda i: i not in values)

    if args.box_key:
        found = {i: list(boxes_in(node, args.box_key)) for i, node in parsed.items()}
        found = {i: b for i, b in found.items() if b}
        bare = [i for i in parsed if i not in found and not holds_nothing(parsed[i])]
        if bare:
            print(f"note         {len(bare)} of {len(parsed)} rows have content but no {args.box_key!r}, "
                  f"for example {name_of(bare[0])}. Is the key spelled another way there?")

        def valid(box):
            return (isinstance(box, list) and len(box) == 4
                    and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in box)
                    and 0 <= box[0] < box[2] <= args.box_max and 0 <= box[1] < box[3] <= args.box_max)

        sweep("box is out of range or empty", found, lambda i: not all(valid(b) for b in found[i]))
        lanes, largest = {}, 0
        for i, boxes in found.items():
            good = [b for b in boxes if valid(b)]
            if good:
                lane = str(pick(rows[i], args.lane_field)) if args.lane_field else "all rows"
                lanes.setdefault(lane, []).append(statistics.mean(b[3] - b[1] > b[2] - b[0] for b in good))
                largest = max(largest, *(max(b) for b in good))
        for lane, shares in lanes.items():
            share, mostly = statistics.median(shares), sum(s > args.max_tall_share for s in shares)
            bad = share > args.max_tall_share
            print(f"{'FAIL' if bad else 'ok':<12} box axes, {lane}: on the median row, {share:.0%} of boxes are taller than "
                  f"wide. {mostly} of {len(shares)} rows are mostly tall. Swapped x and y pass every range check.")
            if bad:
                failed.append(f"box axes, {lane}")
        if lanes and not args.lane_field:
            print("NOT CHECKED  box axes per source: a swapped source under half of the file hides in the median. "
                  "Pass --lane-field.")
        if lanes and largest < args.box_max / 2:
            print(f"FAIL         box scale: the largest coordinate is {largest:g}, but --box-max is {args.box_max:g}")
            failed.append("box scale")

    if not args.box_key and any(re.search(r'"(bbox|box)[^"]*"\s*:', text) for text in texts.values()):
        print("NOT CHECKED  boxes: some targets hold boxes. Pass --box-key.")

    empties = [i for i in texts if not texts[i].strip() or (i in values and holds_nothing(values[i]))]
    if empties and args.allow_no_empty:
        report("empty answers", len(empties), len(texts), "--allow-no-empty says that none is correct.", name_of(empties[0]))
    elif not empties and not args.allow_no_empty:
        print(f"FAIL         empty answers: 0 of {len(texts)} rows. If a blank input is possible, "
              "the model never sees the right answer to it. If not, pass --allow-no-empty.")
        failed.append("empty answers")
    else:
        print(f"ok           empty answers: {len(empties)} of {len(texts)} rows")

    if texts:
        runs = {i: max(map(longest_run, decoded[i]), key=lambda run: run[0]) for i in texts}
        worst = max(runs, key=lambda i: runs[i][0])
        note = f"Longest run: {runs[worst][0]} times {runs[worst][1][:30]!r} in {name_of(worst)}."
        if args.max_run:
            sweep("repeated run is too long", texts, lambda i: runs[i][0] > args.max_run, note)
        else:
            print(f"NOT CHECKED  repeated runs: pass --max-run. {note}")

    if args.tokens_field:
        def is_count(value):  # pandas writes 812.0 for a whole column if one row has no value
            return isinstance(value, (int, float)) and not isinstance(value, bool) and value == value
        counted = [i for i in everything if is_count(rows[i].get(args.tokens_field))]
        sweep("row is over the token limit", counted, lambda i: rows[i][args.tokens_field] > args.max_tokens,
              "Count at the image size you really train on. Drop these rows; a cut target has no ending.")
        if len(counted) < len(rows):
            print(f"FAIL         token counts: {len(rows) - len(counted)} rows have none")
            failed.append("token counts")
    else:
        print("NOT CHECKED  length: pass --tokens-field and --max-tokens")

    if args.old:
        compare(args, load(args.old), rows, failed)
    else:
        print("NOT CHECKED  change since the last training file: pass --old")

    seen, repeated = set(), 0
    for row in rows:
        content = json.dumps({k: v for k, v in row.items() if k != args.id_field}, sort_keys=True)
        key = hashlib.sha256(content.encode()).digest()
        repeated += key in seen
        seen.add(key)
    print(f"note         {repeated} rows repeat an earlier row in every field except the id. Is that dose intended?")

    print(f"\n{'FAIL: ' + ', '.join(failed) if failed else 'PASS on the checks that ran'} ({len(rows)} rows)")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        print(f"CANNOT CHECK: {type(error).__name__}: {error}")
        sys.exit(2)
