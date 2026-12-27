#!/usr/bin/env python3
"""Stop a paid run that has no question, no proof of its inputs, or too many failed arms behind it.

    python launch_gate.py card.toml                        check only
    python launch_gate.py card.toml -- python train.py --config run.json     check, record, then launch
    python launch_gate.py card.toml --fingerprint          print the line that batch and rehearsal logs must hold
    python launch_gate.py card.toml --close lose --evidence scores.json      record win, lose, tie or void

Copy assets/run-card.toml to start a card. Paths in a card start at the card's folder. The record of runs is
runs.jsonl at the root of the git repository, or beside the card if there is none, so that cards in different
folders share it. The gate checks that proof exists and belongs to this config. It can't check that the proof is
honest, so a person or a second agent still reads it.
Exit codes: 0 passed, 1 blocked, 2 could not be checked. After a launch, the exit code of the command.
"""
import argparse
import hashlib
import json
import pathlib
import re
import shlex
import statistics
import subprocess
import sys
import time
import tomllib

EMPTY = {"", "todo", "tbd", "n/a", "na", "none", "?", "...", "unknown"}
OUTCOMES = ("win", "lose", "tie", "void")
CONFIGS = (".json", ".toml", ".yaml", ".yml")
# Only a setting that names or stores the run may be ignored. Anything else can change the result.
HARMLESS = re.compile(r"(^|[._-])(name|dir|output|log|logging|save|report|tag|tags|note|notes|project|id)([._-]|$)", re.I)


def stop(message):
    print(f"CANNOT CHECK: {message}")
    sys.exit(2)


def read_config(path):
    try:
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".json":
            data = json.loads(text)
        elif path.suffix == ".toml":
            data = tomllib.loads(text)
        elif path.suffix in (".yaml", ".yml"):
            import yaml
            data = yaml.safe_load(text)
        else:
            stop(f"{path} must be .json, .toml or .yaml")
    except ImportError:
        stop(f"{path} needs PyYAML. Run the gate with: uv run --with pyyaml python launch_gate.py ...")
    except (OSError, ValueError) as error:
        stop(f"{path}: {error}")
    except Exception as error:  # PyYAML has its own error classes
        stop(f"{path}: {error}")
    if not isinstance(data, dict) or not data:
        stop(f"{path} holds no settings")
    return data


def flat(data, prefix=""):
    result = {}
    for key, value in data.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict) and value:
            result.update(flat(value, name + "."))
        else:
            result[name] = value
    return result


def as_number(value):
    try:
        return float(value)
    except ValueError:
        return None


def mismatch(wanted, found):
    """Return the realized value that is not what a person meant, or None. A pair [low, high] binds every line."""
    numbers = [as_number(value) for value in found]
    if isinstance(wanted, list) and len(wanted) == 2:
        return next((f for f, n in zip(found, numbers) if n is None or not wanted[0] <= n <= wanted[1]), None)
    if isinstance(wanted, (int, float)) and not isinstance(wanted, bool):
        if None in numbers:
            return found[numbers.index(None)]
        middle = statistics.median(numbers)
        return None if abs(middle - wanted) <= 0.1 * abs(wanted) else f"{middle:g}"
    return next((f for f in found if str(wanted).strip().lower() != f.lower()), None)


def read_ledger(path):
    if not path.exists():
        return []
    try:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except ValueError as error:
        stop(f"{path}: {error}")


def record(path, **row):
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({**row, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")


class Card:
    def __init__(self, path):
        self.path, self.folder, self.faults = path, path.parent, []
        try:
            self.data = tomllib.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            stop(f"{path}: {error}")
        root = next((f for f in (self.folder, *self.folder.parents) if (f / ".git").exists()), self.folder)
        self.ledger = root / "runs.jsonl"

    def get(self, name):
        value = self.data
        for part in name.split("."):
            value = value.get(part) if isinstance(value, dict) else None
        return value

    def words(self, name, why):
        value = self.get(name)
        if not isinstance(value, str) or value.strip().lower() in EMPTY:
            self.faults.append(f"{name} is missing: {why}")
            return None
        return value.strip()

    def number(self, name, least):
        value = self.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not least <= value < float("inf"):
            self.faults.append(f"{name} must be a number, {least:g} or more")

    def proof(self, name, why, fingerprint=None):
        value = self.words(f"proof.{name}", why)
        if not value:
            return
        path = self.folder / value
        if not path.is_file() or not path.stat().st_size:
            self.faults.append(f"proof.{name}: {value} does not exist or is empty")
        elif fingerprint and fingerprint.encode() not in path.read_bytes():
            self.faults.append(f"proof.{name}: {value} does not hold \"{fingerprint}\", so it belongs to another config")

    def intent(self):
        """Compare what the batch log says the model received with what a person meant, not with the config."""
        wanted = self.get("intent")
        if not isinstance(wanted, dict) or not wanted:
            self.faults.append("intent is missing: write what one batch must hold, for example image_tokens = 1950")
            return
        batch = self.get("proof.batch")
        path = self.folder / batch if isinstance(batch, str) and batch.strip() else None
        if path is None or not path.is_file():
            return  # already reported by proof()
        found = {}
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split(None, 2)
            if len(parts) == 3 and parts[0] == "realized":
                found.setdefault(parts[1], []).append(parts[2].strip())
        for name, value in wanted.items():
            if name not in found:
                self.faults.append(f"intent.{name}: the batch log has no line \"realized {name} ...\"")
            elif (real := mismatch(value, found[name])) is not None:
                self.faults.append(f"intent.{name}: you meant {value}, but the batch had {real}")

    def test_mark(self):
        value = self.get("shared.test")
        path = self.folder / value if isinstance(value, str) and value.strip() else None
        return hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path and path.is_file() else None

    def config(self):
        value = self.get("config")
        if not isinstance(value, str) or not value.strip():
            stop("config is missing: name the file that the launch command reads")
        return self.folder / value

    def inputs(self):
        """Files that the config names, such as data and prompt files, plus the card's own list."""
        named = [v for v in flat(read_config(self.config())).values() if isinstance(v, str)]
        for value in flat(read_config(self.config())).values():
            if isinstance(value, list):
                named += [v for item in value for v in (item.values() if isinstance(item, dict) else [item]) if isinstance(v, str)]
        files = set()
        for name in named + list(self.get("files") or []):
            for base in (self.config().parent, self.folder, pathlib.Path.cwd()):
                try:
                    if name and (base / name).is_file():
                        files.add((base / name).resolve())
                        break
                except (OSError, ValueError):
                    pass
        return sorted(files)

    def fingerprint(self):
        try:
            digest = hashlib.sha256(self.config().read_bytes())
            for path in self.inputs():
                with open(path, "rb") as handle:
                    digest.update(hashlib.file_digest(handle, "sha256").digest())
            return "config " + digest.hexdigest()[:16]
        except OSError as error:
            stop(error)


def command_faults(card, command):
    """The command must read the checked config, and every setting it adds must be on the card."""
    config, faults = card.config().resolve(), []
    launcher = card.get("launcher")
    parts = [piece for part in command for piece in (shlex.split(part) if " " in part else [part])]
    values = [part.split("=", 1)[-1] for part in parts]
    named = any(v and pathlib.Path(v).resolve() == config for v in values)
    hydra = any(p.lstrip("-") in ("config-name", "cn") and following in (config.name, config.stem)
                for p, following in zip(parts, parts[1:])) or any(
                    p.lstrip("-").split("=")[0] in ("config-name", "cn") and p.split("=")[-1] in (config.name, config.stem)
                    for p in parts if "=" in p)
    script = card.folder / launcher if isinstance(launcher, str) and launcher.strip() else None
    if script and script.is_file():
        inside = config.name in script.read_text(encoding="utf-8", errors="replace")
        if not any(pathlib.Path(v).resolve() == script.resolve() for v in values if v):
            faults.append(f"the launch command doesn't run launcher {launcher}")
    else:
        inside = False
    if not (named or hydra or inside):
        faults.append(f"the launch command doesn't name {card.get('config')}, so the checked config may not be the one that "
                      "runs. If a job script reads it, name that script in launcher")
    others = [v for v in values if v.endswith(CONFIGS) and pathlib.Path(v).resolve() != config
              and pathlib.Path(v).is_file() and v not in (card.get("args") or [])]
    if others:
        faults.append(f"the launch command also names {others}. Which config does the trainer read?")
    allowed = [str(a) for a in card.get("args") or []]
    extra = [p for p in parts[1:] if (p.startswith("-") and p != "-c" or re.match(r"[\w.+~]+=", p)) and p not in allowed
             and pathlib.Path(p.split("=", 1)[-1]).resolve() != config
             and p.lstrip("-").split("=")[0] not in ("config", "config-name", "cn", "m")]
    if extra:
        faults.append(f"the launch command adds {extra}. An option can override the checked config. Put a setting in the config, "
                      "and list a harmless option in args on the card")
    return faults


def check(card, max_arms):
    card.words("id", "a name for this run")
    failure = card.words("failure", "a short fixed name for the problem. Every arm on that problem uses the same one")
    card.words("question", "the one question this run answers")
    for outcome in ("win", "lose", "tie"):
        card.words(f"decide.{outcome}", "the result in numbers, and what you do next")
    plans = [card.get(f"decide.{outcome}") for outcome in ("win", "lose", "tie")]
    if all(isinstance(p, str) for p in plans) and len({" ".join(re.findall(r"\w+", p.lower())) for p in plans}) == 1:
        card.faults.append("decide: every outcome leads to the same step, so the run decides nothing")
    if isinstance(plans[0], str) and not re.search(r"\d", plans[0]):
        card.faults.append("decide.win needs a number, set before the run")
    card.number("limit.usd", 0)
    card.number("limit.hours", 0.01)
    card.words("limit.enforced_by", "what ends the job if this session dies")

    changed = card.get("changed")
    ignore = card.get("ignore") or []
    if not (isinstance(changed, list) and all(isinstance(c, str) for c in changed) and isinstance(ignore, list)):
        card.faults.append("changed must be a list of config keys, and so must ignore")
        changed = None
    config = flat(read_config(card.config()))
    rows = read_ledger(card.ledger)
    parent = card.words("parent_config", 'the config of the run you compare with, or "first" for the first run on a problem')
    if parent == "first":
        if any(r.get("event") == "launch" and r.get("failure") == failure for r in rows):
            card.faults.append(f"parent_config is \"first\", but {failure!r} already has runs. Name the one you compare with")
    elif parent and changed is not None:
        before = flat(read_config(card.folder / parent))
        gone = object()
        differ = {k for k in before.keys() | config.keys() if before.get(k, gone) != config.get(k, gone)}
        for key in sorted(k for k in ignore if k in differ):
            if HARMLESS.search(key):
                print(f"ignored: {key} differs")
            else:
                card.faults.append(f"ignore holds {key}, which can change the result. Put it in changed")
        real = differ - set(ignore)
        if real != set(changed):
            card.faults.append(f"changed says {sorted(changed)}, but the two configs differ in {sorted(real)}")
        if len(real) > 1:
            card.words("bundle_reason", f"{len(real)} settings change at once, so a result can't name its cause")
        if not real:
            card.words("repeat_reason", "nothing changed. Say if this is a second seed or a noise check")

    mark = card.fingerprint()
    card.proof("cheaper", "the result of the best prompt, and of the base model, on the failing items")
    card.proof("ruler", "the scorer on known answers, and the current model scored more than once")
    card.proof("batch", "one real batch, decoded, from this trainer", mark)
    card.intent()
    card.proof("rehearsal", "about 20 steps through train, save, upload, reload, generate and score", mark)

    if any(r.get("event") == "launch" and r.get("id") == card.get("id") for r in rows):
        card.faults.append(f"id {card.get('id')!r} was launched before. Use a new id")
    arms, sweeps, tests, ours = [], {}, set(), set()
    for row in rows:
        if row.get("failure") == failure and row.get("event") == "launch":
            tests.add(row.get("shared_test"))
            ours.add(row["id"])
            if row.get("sweep"):  # one planned sweep is one arm, up to five runs
                sweeps[row["sweep"]] = sweeps.get(row["sweep"], 0) + 1
                if 1 < sweeps[row["sweep"]] <= 5:
                    continue
            arms.append(row["id"])
        elif row.get("event") == "close" and row.get("id") in ours:
            if row["outcome"] == "win":
                arms = []
            elif row["outcome"] == "void" and row["id"] in arms:
                arms.remove(row["id"])
    in_sweep = 0 < sweeps.get(card.get("sweep"), 0) < 5
    if failure and len(arms) >= max_arms and not in_sweep:
        closed = {r.get("id") for r in rows if r.get("event") == "close"}
        still_open = [a for a in arms if a not in closed]
        if still_open:
            card.faults.append(f"{len(arms)} arms on {failure!r} without a win, and no result for {still_open}. Close them")
        shared = card.get("shared.causes")
        if not isinstance(shared, list) or len({str(s).strip().lower() for s in shared} - EMPTY) < 2:
            card.faults.append(f"{len(arms)} arms on {failure!r} without a win. In shared.causes, name at least two things "
                               "that all of them had in common and that could be the real cause")
        value = card.words("shared.test", "the file with the result of a test of one shared cause")
        if value and not ((card.folder / value).is_file() and (card.folder / value).stat().st_size):
            card.faults.append(f"shared.test: {value} does not exist or is empty")
        elif value and card.test_mark() in tests:
            card.faults.append(f"shared.test: {value} already justified an earlier arm. Test another shared cause")
    return card.faults


def main():
    argv, command = sys.argv[1:], None
    if "--" in argv:
        argv, command = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("card", type=pathlib.Path)
    parser.add_argument("--fingerprint", action="store_true")
    parser.add_argument("--close", choices=OUTCOMES)
    parser.add_argument("--evidence", type=pathlib.Path, help="the scores or outputs behind the outcome")
    parser.add_argument("--max-arms", type=int, default=3, help="arms on one failure without a win (default 3)")
    args = parser.parse_args(argv)
    card = Card(args.card.resolve())

    if args.fingerprint:
        print(card.fingerprint())
        return 0
    if args.close:
        rows, name = read_ledger(card.ledger), card.get("id")
        if not any(r.get("event") == "launch" and r.get("id") == name for r in rows):
            stop(f"{name!r} was never launched through this gate")
        if any(r.get("event") == "close" and r.get("id") == name for r in rows):
            print(f"BLOCKED: {name!r} is closed already. A later correction goes in the notes and in every file that cites it")
            return 1
        if not args.evidence or not args.evidence.is_file() or not args.evidence.stat().st_size:
            print("BLOCKED: --evidence must name a file with the scores or the error log")
            return 1
        record(card.ledger, event="close", id=name, outcome=args.close, evidence=str(args.evidence))
        print(f"CLOSED {name}: {args.close}. Next step on the card: {card.get(f'decide.{args.close}') or 'run it again'}")
        return 0

    faults = check(card, args.max_arms)
    if command is not None:
        faults += command_faults(card, command)
    for fault in faults:
        print(f"BLOCKED: {fault}")
    if faults:
        return 1
    covered = [path.name for path in card.inputs()]
    print(f"PASSED: {card.get('id')}. {card.fingerprint()}")
    print(f"The fingerprint covers the config and {len(covered)} files it names{': ' + ', '.join(covered[:5]) if covered else ''}. "
          "Data in a folder or in cloud storage is NOT CHECKED")
    if command:
        record(card.ledger, event="launch", id=card.get("id"), failure=card.get("failure"),
               config=card.fingerprint(), usd=card.get("limit.usd"), sweep=card.get("sweep"),
               shared_test=card.test_mark(), command=command)
        return subprocess.run(command).returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
