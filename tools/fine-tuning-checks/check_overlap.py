#!/usr/bin/env python3
"""Look for test items inside the training data by content, not only by id.

Both files have one JSON object per line. Every field is optional:
    {"id": "page-1", "document": "source file or document name", "text": "answer text", "image": "path.png"}

    python check_overlap.py --train train.jsonl [more.jsonl ...] --eval eval.jsonl [--text-field user_query]

Without "text", the script picks the input field that both files share, such as "prompt" or "user_query", and names it.

Before it reports, the script hides one copied test item in the training rows and proves that each method
finds it. It also lists test items that no content method could check.
Exit codes: 0 no overlap, 1 overlap found, 2 something could not be checked.
"""
import argparse
import hashlib
import json
import pathlib
import re
import sys
import unicodedata

# Chinese, Japanese, Korean, Thai, Lao and Khmer run words together, so each of their letters counts as one word.
JOINED = "\u0e00-\u0eff\u1780-\u17ff\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af"
WORD = re.compile(f"[{JOINED}]|[^\\W_{JOINED}]+")


def words_in(value):
    return WORD.findall(unicodedata.normalize("NFKC", str(value)).lower())


def load(path):
    rows = []
    try:
        with open(path, encoding="utf-8-sig") as handle:
            for number, line in enumerate(handle, 1):
                if line.strip():
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        print(f"CANNOT CHECK: {path}, line {number} is not an object")
                        sys.exit(2)
                    if row.get("id") in (None, ""):  # accept clip_id and the like, or name the line
                        other = next((k for k in row if k.lower().endswith("_id") and row[k] not in (None, "")), None)
                        row["id"] = row[other] if other else f"{pathlib.Path(path).name} line {number}"
                    rows.append({**row, "_folder": pathlib.Path(path).parent})
    except (OSError, ValueError) as error:
        print(f"CANNOT CHECK: {path}, after {len(rows)} rows: {error}")
        sys.exit(2)
    if not rows:
        print(f"CANNOT CHECK: {path} is empty")
        sys.exit(2)
    return rows


INPUT_NAMES = ("text", "input", "prompt", "question", "query", "message", "instruction", "source", "transcript", "content")


def as_text(value):
    """A string as it is. For a chat, the user turns."""
    if isinstance(value, list) and value and all(isinstance(turn, dict) for turn in value):
        return " ".join(str(turn.get("content", "")) for turn in value if turn.get("role") == "user")
    return value if isinstance(value, str) else ""


def choose_text(train, test, wanted):
    """Fill row["text"] from the field that holds the model's input. Return its name, or None."""
    def share(rows, name):
        return sum(bool(as_text(row.get(name)).strip()) for row in rows) / len(rows)
    skip = {"id", "document", "image", "_folder"}
    shared = [n for n in test[0] if n not in skip and share(test, n) > 0.5 and share(train, n) > 0.5]
    if wanted:
        if not (share(test, wanted) and share(train, wanted)):
            print(f"CANNOT CHECK: no readable field {wanted!r} in both files. Shared text fields: {shared}")
            sys.exit(2)
        name = wanted
    elif any(row.get("text") for row in train + test):
        return "text"
    else:
        named = [n for key in INPUT_NAMES for n in shared if key in n.lower()]
        name = named[0] if named else None
        if name is None:
            return None
    for row in train + test:
        row["text"] = as_text(row.get(name))
    return name


def plain(value):
    return " ".join(words_in(value))


def document_key(value):
    """Drop folders, extension and page number, so page 3 and page 9 of one file match."""
    extension = re.compile(r"\.(pdf|png|jpe?g|tiff?|webp|docx?)$", re.I)
    path = pathlib.PurePosixPath(str(value).replace("\\", "/"))
    numbered = re.fullmatch(r"((page|pg|p)[_\-\s]*)?\d+\.(png|jpe?g|tiff?|webp)", path.name, re.I)
    if numbered and (path.name[0].isdigit() and path.parent.name
                     or re.fullmatch(r"pages?|images?|imgs?|png|jpe?g", path.parent.name, re.I)):
        print(f"CANNOT CHECK: \"document\" {str(value)!r} names a page, not a document. Put the source document there")
        sys.exit(2)
    for name in (path.name, path.parent.name):  # "report/page_3.png" has its document name in the folder
        name = re.sub(r"(^|[_\-\s.])(page|pg|p)[_\-\s]*\d+$", "", extension.sub("", name), flags=re.I)
        key = plain(extension.sub("", name))
        if key:
            return key
    return None


class Overlap:
    def __init__(self, near, min_words):
        self.near, self.min_words = near, min_words
        self.images = {}

    def words(self, row):
        words = words_in(row.get("text") or "")
        return words if len(words) >= self.min_words else None

    def id(self, row):
        return plain(row["id"])

    def document(self, row):
        return document_key(row["document"]) if row.get("document") else None

    def text(self, row):
        words = words_in(row.get("text") or "")  # a whole short text counts too: support questions, labels, commands
        return hashlib.sha256(" ".join(words).encode()).hexdigest() if len(words) >= min(4, self.min_words) else None

    def without_numbers(self, row):
        """The same sentence with another date, amount or ticket number."""
        words = [word for word in words_in(row.get("text") or "") if not re.search(r"\d", word)]
        return " ".join(words) if len(words) >= min(4, self.min_words) else None

    def image(self, row):
        path = row.get("image")
        if not path:
            return None
        if not isinstance(path, str):
            print(f"CANNOT CHECK: \"image\" must be one path. Row {row['id']!r} holds a {type(path).__name__}")
            sys.exit(2)
        path = row["_folder"] / path  # a relative path starts at the JSON Lines file
        if path not in self.images:
            try:
                self.images[path] = hashlib.sha256(path.read_bytes()).hexdigest()
            except (OSError, ValueError):
                self.images[path] = None
        return self.images[path]

    def shingles(self, row):
        words = self.words(row)
        return {hash(tuple(words[i:i + 5])) for i in range(len(words) - 4)} if words else None

    def find(self, train, test):
        """Return {method: ({eval index: train id}, number of eval rows this method could check)}."""
        result = {}
        for name in ("id", "document", "text", "text, other numbers", "image"):
            key = self.without_numbers if name == "text, other numbers" else getattr(self, name)
            index = {}
            for row in train:
                if key(row):
                    index.setdefault(key(row), row["id"])
            keys = [key(row) for row in test]
            checked = sum(bool(k) for k in keys) if index else 0
            result[name] = ({i: index[k] for i, k in enumerate(keys) if k and k in index}, checked)
        # Index the test side only. It is small, and a training file of 200,000 pages does not fit in memory.
        index, sizes, best, any_text = {}, {}, {}, False
        for i, row in enumerate(test):
            mine = self.shingles(row)
            if mine:
                sizes[i] = len(mine)
                for shingle in mine:
                    index.setdefault(shingle, []).append(i)
        for row in train:
            counts, theirs = {}, self.shingles(row) or ()
            any_text = any_text or bool(theirs)
            for shingle in theirs:
                for i in index.get(shingle, ()):
                    counts[i] = counts.get(i, 0) + 1
            for i, count in counts.items():
                if count > best.get(i, (0, None))[0]:
                    best[i] = (count, row["id"])
        hits = {i: name for i, (count, name) in sorted(best.items()) if count / sizes[i] >= self.near}
        result["similar text"] = (hits, len(sizes) if any_text else 0)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", required=True, nargs="+")
    parser.add_argument("--eval", required=True)
    parser.add_argument("--text-field", help="the field with the model's input, if it isn't called text")
    parser.add_argument("--near", type=float, default=0.6, help="share of a test item's 5-word phrases that count as a copy")
    parser.add_argument("--min-words", type=int, default=20, help="ignore shorter texts, which match by chance")
    parser.add_argument("--show", type=int, default=5)
    args = parser.parse_args()
    train, test = [row for path in args.train for row in load(path)], load(args.eval)
    field = choose_text(train, test, args.text_field)
    print(f"text field: {field or 'none found. Name it with --text-field'}")
    finder = Overlap(args.near, args.min_words)

    # Prove that each method can find a known copy.
    problems = []
    for name in ("id", "document", "text", "text, other numbers", "image", "similar text"):
        field = {"similar text": finder.shingles, "text, other numbers": finder.without_numbers}.get(name) or getattr(finder, name)
        planted = next((row for row in test if field(row)), None)
        if planted is None:
            continue
        copy = dict(planted) if name == "id" else {**planted, "id": "planted copy under another name"}
        if name == "similar text":
            copy["text"] = "unrelated opening words " + str(planted["text"])
        hits, _ = finder.find(train[:200] + [copy], [planted])[name]
        if 0 not in hits:
            problems.append(f"the {name} method missed a planted copy")

    result = finder.find(train, test)
    bad = {i for name, (hits, _) in result.items() if name != "text, other numbers" for i in hits}
    for name, (hits, checked) in result.items():
        print(f"{name:<19} {len(hits):>6} of {len(test)} test items found in training   ({checked} could be checked)")
        for i in list(hits)[: args.show]:
            print(f"               {test[i]['id']}  <-  {hits[i]}")
        if name == "text, other numbers" and set(hits) - bad:
            problems.append(f"{len(set(hits) - bad)} test items equal a training item except for numbers. If the number is only a "
                            "ticket or a tag, this is a copy. If the model must read the numbers, it may be fine. Look at them")
    content = [name for name in ("document", "text", "image", "similar text")]
    has_index = {name: result[name][1] > 0 for name in content}
    fields = {"document": finder.document, "text": finder.text, "image": finder.image, "similar text": finder.shingles}
    blind = [row["id"] for row in test if not any(has_index[n] and fields[n](row) for n in content)]
    if blind:
        problems.append(f"{len(blind)} test items could be checked by id only, for example {blind[0]!r}")

    has_key = {n: any(fields[n](row) for row in test) for n in ("document", "text", "image")}
    unseen = [row["id"] for row in train if not any(has_key[n] and fields[n](row) for n in has_key)]
    if unseen:
        problems.append(f"{len(unseen)} of {len(train)} training rows share no readable document, text or image field "
                        f"with the test items, for example {unseen[0]!r}. Text under 4 words is skipped, and text under {args.min_words} words is compared only as a whole (--min-words)")
    for side, rows in (("training", train), ("test", test)):
        missing = [row["image"] for row in rows if row.get("image") and not finder.image(row)]
        if missing:
            problems.append(f"{len(missing)} {side} images could not be opened, for example {missing[0]!r}")

    print("\nA rotated, cropped or rescanned copy has other bytes. Compare source documents to catch those.")
    if bad:
        print(f"FAIL: {len(bad)} of {len(test)} test items ({len(bad) / len(test):.0%}) are in the training data")
        by_id = bad - {i for name in content for i in result[name][0]}
        if by_id:
            print(f"note: {len(by_id)} of these match by id only. If your ids are row numbers, that is no leak. Make them unique")
    for problem in problems:
        print(f"NOT CHECKED: {problem}")
    if not bad and not problems:
        print(f"PASS: {len(test)} test items against {len(train)} training rows")
    sys.exit(1 if bad else 2 if problems else 0)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        print(f"CANNOT CHECK: {type(error).__name__}: {error}")
        sys.exit(2)
