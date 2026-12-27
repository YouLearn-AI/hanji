"""Every check must pass on good input and fail on input with a known fault.

    uv run --with numpy python test_scripts.py     (without numpy, the adapter tests are skipped)
"""
import json
import pathlib
import random
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from check_batch import describe_batch  # noqa: E402

try:
    import numpy as np
except ImportError:
    np = None


class Case(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.dir = pathlib.Path(self.folder.name)

    def file(self, name, rows):
        path = self.dir / name
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return str(path)

    def run_script(self, name, *args, code):
        done = subprocess.run([sys.executable, str(HERE / name), *map(str, args)], capture_output=True, text=True)
        self.assertEqual(done.returncode, code, done.stdout + done.stderr)
        return done.stdout


class CompareRuns(Case):
    def runs(self, name, shift, noise=0.01, draws=3, items=60, per_cluster=2):
        rng = random.Random(name)
        level = random.Random("items")
        base = [level.uniform(0.5, 0.8) for _ in range(items)]
        return [self.file(f"{name}{d}.jsonl", [
            {"id": f"p{i}", "cluster": f"d{i // per_cluster}", "score": base[i] + shift + rng.gauss(0, noise)}
            for i in range(items)]) for d in range(draws)]

    def test_real_gain(self):
        out = self.run_script("compare_runs.py", "--base", *self.runs("a", 0), "--cand", *self.runs("b", 0.05),
                              "--require", "improvement", code=0)
        self.assertIn("\nBETTER", out)

    def test_real_loss_and_direction(self):
        a, b = self.runs("a", 0), self.runs("b", -0.05)
        self.assertIn("\nWORSE", self.run_script("compare_runs.py", "--base", *a, "--cand", *b, code=0))
        self.assertIn("\nBETTER", self.run_script("compare_runs.py", "--base", *a, "--cand", *b,
                                                "--lower-is-better", code=0))
        self.run_script("compare_runs.py", "--base", *a, "--cand", *b, "--require", "no-regression",
                        "--margin", 0.02, code=1)

    def test_same_model_is_not_a_gain(self):
        verdicts = [self.run_script("compare_runs.py", "--base", *self.runs(f"a{s}", 0, 0.05),
                                    "--cand", *self.runs(f"b{s}", 0, 0.05), "--rounds", 1000, code=0)
                    for s in range(20)]
        self.assertGreaterEqual(sum("NOT RESOLVED" in v for v in verdicts), 18)

    def test_few_documents_cannot_win(self):
        a = self.runs("a", 0, per_cluster=20)
        b = self.runs("b", 0.05, per_cluster=20)
        self.assertIn("3 clusters can never reach 0.05", self.run_script("compare_runs.py", "--base", *a, "--cand", *b, code=0))

    def test_single_run_is_not_enough(self):
        out = self.run_script("compare_runs.py", "--base", *self.runs("a", 0, draws=1),
                              "--cand", *self.runs("b", 0.05, draws=1), "--require", "improvement", code=1)
        self.assertIn("has one run", out)

    def test_refuses_bad_input(self):
        good = self.file("g.jsonl", [{"id": "a", "score": 1}, {"id": "b", "score": 0.5}])
        for name, rows in {
            "empty": [],
            "missing": [{"id": "a", "score": 1}],
            "twice": [{"id": "a", "score": 1}, {"id": "a", "score": 1}],
            "text": [{"id": "a", "score": "1"}, {"id": "b", "score": 1}],
            "null": [{"id": "a", "score": None}, {"id": "b", "score": 1}],
        }.items():
            with self.subTest(name):
                self.run_script("compare_runs.py", "--base", good, "--cand", self.file("x.jsonl", rows), code=2)
        broken = self.dir / "broken.jsonl"
        broken.write_text("{")
        endless = self.file("i.jsonl", [{"id": "a", "score": float("inf")}, {"id": "b", "score": 1}])
        for path in (broken, endless, self.dir / "not there.jsonl"):
            with self.subTest(path):
                self.run_script("compare_runs.py", "--base", good, "--cand", path, code=2)
        self.run_script("compare_runs.py", "--base", good, good, "--cand", good, code=2)

    def test_missing_score_cannot_win(self):
        rows = [{"id": f"p{i}", "score": 0.5 + i / 100} for i in range(10)]
        a, b = self.file("a.jsonl", rows), self.file("b.jsonl", [{**rows[0], "score": None}, *rows[1:]])
        self.run_script("compare_runs.py", "--base", a, "--cand", b, "--null-as", 0, code=0)
        self.run_script("compare_runs.py", "--base", a, "--cand", b, "--null-as", 2, code=2)
        self.run_script("compare_runs.py", "--base", a, "--cand", b, "--null-as", 0, "--lower-is-better", code=2)

    def test_no_regression_needs_evidence(self):
        gate = ("--require", "no-regression", "--margin", 0.02)
        a, b = self.runs("a", 0), self.runs("b", 0)
        self.run_script("compare_runs.py", "--base", *a, "--cand", *b, *gate, code=0)
        a, b = self.runs("a", 0, per_cluster=60), self.runs("b", 0.01, per_cluster=60)
        self.run_script("compare_runs.py", "--base", *a, "--cand", *b, *gate, code=1)

    def test_more_runs_see_more(self):
        a, b = self.runs("a", 0, 0.05, draws=10), self.runs("b", 0.015, 0.05, draws=10)
        self.assertIn("\nBETTER", self.run_script("compare_runs.py", "--base", *a, "--cand", *b, code=0))

    def test_whole_run_noise_is_not_a_gain(self):
        def drift(name, moves):
            return [self.file(f"{name}{d}.jsonl", [{"id": f"p{i}", "score": 0.5 + i / 200 + move + i % 3 / 1000}
                                                   for i in range(60)]) for d, move in enumerate(moves)]
        out = self.run_script("compare_runs.py", "--base", *drift("a", (0, 0.02)), "--cand", *drift("b", (0.02, 0.03)), code=0)
        self.assertIn("repeat runs of one model", out)


SCORER = """
import json, sys
rows = lambda p: [json.loads(l)["output"] for l in open(p) if l.strip()]
gold, pred = rows(sys.argv[1]), rows(sys.argv[2])
{body}
"""
F1 = """
def f1(g, p):
    g, p = g.split(), p.split()
    hit = sum(min(g.count(w), p.count(w)) for w in set(g))
    return 2 * hit / (len(g) + len(p)) if g or p else 1.0
"""


class CheckScorer(Case):
    gold = [{"id": i, "output": t} for i, t in enumerate(["red fox runs home", "blue whale swims far", "tall tree grows up"])]

    def check(self, body, code, gold=None):
        scorer = self.dir / "scorer.py"
        scorer.write_text(SCORER.format(body=body))
        return self.run_script("check_scorer.py", "--gold", self.file("gold.jsonl", gold or self.gold),
                               "--scorer", f"{sys.executable} {scorer} {{gold}} {{pred}}", "--metric", "f1", code=code)

    def test_good_scorer(self):
        self.check(F1 + "assert gold\nprint(json.dumps({'f1': sum(map(f1, gold, pred)) / len(gold)}))", 0)

    def test_empty_file_scores(self):
        out = self.check(F1 + "print(json.dumps({'f1': sum(map(f1, gold, pred)) / max(len(gold), 1)}))", 1)
        self.assertIn("no rows", out)

    def test_skips_empty_answers(self):
        out = self.check(F1 + "assert gold\ns = [f1(g, p) for g, p in zip(gold, pred) if p] or [1.0]\n"
                         "print(json.dumps({'f1': sum(s) / len(s)}))", 1)
        self.assertIn("'empty' answers scored as well as the gold", out)

    def test_ignores_the_item(self):
        out = self.check("assert gold\nprint(json.dumps({'f1': 1.0 if sorted(gold) == sorted(pred) else 0.0}))", 1)
        self.assertIn("'wrong item'", out)

    def test_perfect_is_not_perfect(self):
        self.check(F1 + "assert gold\nprint(json.dumps({'f1': 0.9 * sum(map(f1, gold, pred)) / len(gold)}))", 1)

    def test_no_number(self):
        self.check("print('done')", 2)

    def test_skips_failed_rows(self):
        shown = "print(json.dumps({'f1': sum(s) / len(s)}))"
        skip = "assert gold\ns = [f1(g, p) for g, p in zip(gold, pred) if p]\n"
        self.assertIn("'some empty'", self.check(F1 + skip + shown, 1))
        cut = "assert gold\ns = [f1(g, p) for g, p in zip(gold, pred)]\n"
        self.assertIn("'some missing'", self.check(F1 + cut + shown, 1))

    def test_invented_answers(self):
        gold = [*self.gold, {"id": 9, "output": ""}]
        mean = "print(json.dumps({'f1': sum(s) / len(s)}))"
        skip = "assert gold\npred += [''] * (len(gold) - len(pred))\ns = [f1(g, p) for g, p in zip(gold, pred) if g]\n"
        self.assertIn("invented for an empty item", self.check(F1 + skip + mean, 1, gold))
        self.check(F1 + skip.replace("f1(g, p)", "f1(g, p) if g else float(not p)").replace(" if g]", "]") + mean, 0, gold)
        self.assertIn("NOT CHECKED", self.check(F1 + skip + mean, 0))

    def test_scores_the_gold_only(self):
        self.check("assert gold and gold == pred\nprint(json.dumps({'f1': 1.0}))", 1)

    def test_error_rate(self):
        scorer = self.dir / "scorer.py"
        scorer.write_text(SCORER.format(body=F1 + "assert gold\npred += [''] * (len(gold) - len(pred))\n"
                                        "print('scoring')\nprint(1 - sum(map(f1, gold, pred)) / len(gold))"))
        self.run_script("check_scorer.py", "--gold", self.file("gold.jsonl", self.gold), "--lower-is-better",
                        "--scorer", f"{sys.executable} {scorer} {{gold}} {{pred}}", code=0)

    def test_wrong_answers_must_cost_something(self):
        out = self.check("assert gold\nprint(1.0 if gold == pred else 0.999)", 1)
        self.assertIn("lost only", out)

    def test_missing_command(self):
        self.run_script("check_scorer.py", "--gold", self.file("gold.jsonl", self.gold),
                        "--scorer", "no-such-command {gold} {pred}", code=2)


class CheckTargets(Case):
    def rows(self, count=12, swap=False):
        made = []
        for i in range(count):
            boxes = [[100, 50 * j + 10, 800, 50 * j + 40] for j in range(1, 5)]
            boxes = [[b[1], b[0], b[3], b[2]] for b in boxes] if swap else boxes
            target = json.dumps([{"bbox_2d": b, "text": f"line {i} {j}"} for j, b in enumerate(boxes)])
            made.append({"id": i, "prompt": "Read the page.", "output": target if i else "[]", "num_tokens": 100})
        return made

    def check(self, rows, code):
        prompt = self.dir / "prompt.txt"
        prompt.write_text("Read the page.\n")
        return self.run_script("check_targets.py", "--data", self.file("t.jsonl", rows), "--prompt-file", prompt,
                               "--box-key", "bbox_2d", "--tokens-field", "num_tokens", "--max-tokens", 200,
                               "--max-run", 5, code=code)

    def test_good(self):
        self.check(self.rows(), 0)

    def test_change_since_the_last_file(self):
        lane = lambda name, count, text: [{"id": f"{name}{i}", "prompt": "p", "output": text, "lane": name} for i in range(count)]
        old = self.file("old.jsonl", lane("a", 10, "x" * 50) + lane("b", 10, "y" * 50))
        for count, code, words in ((10, 0, "10 to 10 rows"), (40, 1, "share of b moved")):
            new = self.file("new.jsonl", lane("a", 10, "x" * 50) + lane("b", count, "y" * 50))
            out = self.run_script("check_targets.py", "--data", new, "--old", old, "--lane-field", "lane",
                                  "--allow-no-empty", code=code)
            self.assertIn(words, out)

    def test_faults(self):
        def change(**fields):
            rows = self.rows()
            rows[3].update(fields)
            return rows
        box = lambda b: json.dumps([{"bbox_2d": b, "text": "x"}])
        for words, rows in {
            "box axes": self.rows(swap=True),
            "target is not a string": change(output=[{"text": "x"}]),
            "prompt differs from production": change(prompt="Read this page."),
            "target is not valid JSON": change(output='[{"text": "cut'),
            "box is out of range": change(output=box([10, 10, 1200, 20])),
            "empty answers": self.rows()[1:],
            "repeated run": change(output=json.dumps([{"text": "| " * 40}])),
            "over the token limit": change(num_tokens=900),
            "token counts": change(num_tokens=None),
            "invisible": change(output='[{"text": "a\u200bb"}]'),
        }.items():
            with self.subTest(words):
                self.assertIn(words, self.check(rows, 1).split("FAIL:")[-1])

    def test_no_rows(self):
        self.check([], 2)

    def test_escaped_character_and_run(self):
        rows = self.rows()
        rows[3]["output"] = '[{"text": "a\\u200bb"}]'
        self.assertIn("invisible", self.check(rows, 1).split("FAIL:")[-1])
        rows[3]["output"] = json.dumps([{"text": "same\n" * 40}])
        self.assertIn("repeated run", self.check(rows, 1).split("FAIL:")[-1])

    def test_swapped_minority_shows_per_lane(self):
        rows = [{**r, "lane": "good"} for r in self.rows(30)] + [{**r, "lane": "bad"} for r in self.rows(6, swap=True)]
        out = self.run_script("check_targets.py", "--data", self.file("t.jsonl", rows), "--box-key", "bbox_2d",
                              "--lane-field", "lane", code=1)
        self.assertIn("box axes, bad", out.split("FAIL:")[-1])

    def test_chat_rows(self):
        rows = [{"id": i, "messages": [{"role": "user", "content": "Read."}, {"role": "assistant", "content": f"text {i}"}]}
                for i in range(3)]
        path = self.file("t.jsonl", rows)
        self.run_script("check_targets.py", "--data", path, code=2)
        self.run_script("check_targets.py", "--data", path, "--target-field", "messages.-1.content", "--allow-no-empty", code=0)

    def test_broken_file(self):
        path = self.dir / "cut.jsonl"
        path.write_text('{"output": "a"}\n{"outp')
        self.run_script("check_targets.py", "--data", path, code=2)


class CheckOverlap(Case):
    def row(self, name, seed, **more):
        rng = random.Random(seed)
        return {"id": name, "text": " ".join(rng.choice("abcdefghij") + str(rng.randrange(900)) for _ in range(60)), **more}

    def check(self, train, test, code):
        return self.run_script("check_overlap.py", "--train", self.file("a.jsonl", train),
                               "--eval", self.file("b.jsonl", test), code=code)

    def setUp(self):
        super().setUp()
        self.train = [self.row(f"t{i}", i, document=f"train_{i}.pdf") for i in range(20)]

    def test_clean(self):
        self.check(self.train, [self.row("e1", 100, document="other.pdf")], 0)

    def test_copies_under_new_names(self):
        same = self.train[4]
        cases = {
            "same text": {**same, "id": "new", "document": "new.pdf"},
            "edited text": {**same, "id": "new", "document": "new.pdf", "text": "extra " + same["text"][:-20]},
            "same document": self.row("new", 100, document="folder/TRAIN_4_page_9.png"),
            "same id": self.row("t4", 100, document="new.pdf"),
        }
        for name, row in cases.items():
            with self.subTest(name):
                self.check(self.train, [row], 1)

    def test_same_image(self):
        for name in ("one.png", "two.png"):
            (self.dir / name).write_bytes(b"same pixels")
        self.check([{"id": "t", "image": str(self.dir / "one.png")}],
                   [{"id": "e", "image": str(self.dir / "two.png")}], 1)

    def test_id_only_is_not_a_pass(self):
        self.assertIn("by id only", self.check(self.train, [{"id": "e1"}], 2))

    def test_similar_names_are_not_one_document(self):
        self.check([self.row("t", 1, document="group1.pdf")], [self.row("e", 2, document="group2.pdf")], 0)

    def test_page_file_in_a_document_folder(self):
        self.check([self.row("t", 1, document="report/page_3.png")], [self.row("e", 2, document="scans/report.pdf")], 1)

    def test_page_name_is_not_a_document(self):
        for name in ("docA/0001.png", "docA/pages/page_1.png"):
            with self.subTest(name):
                self.assertIn("names a page", self.check(self.train, [self.row("e", 100, document=name)], 2))

    def test_row_number_ids_are_explained(self):
        self.assertIn("match by id only", self.check(self.train, [self.row("t1", 100, document="other.pdf")], 1))

    def test_short_text(self):
        train = [{"id": f"t{i}", "text": f"please reset my {i} password"} for i in range(5)]
        self.check(train, [{"id": "e", "text": "Please reset my 3 password"}], 1)

    def test_text_without_spaces(self):
        text = "\u6587\u66f8\u3092\u8aad\u307f\u53d6\u308b\u5c0f\u3055\u306a\u6a21\u578b" * 4
        self.check([{"id": "t", "text": text}], [{"id": "e", "text": "\u65b0" + text}], 1)

    def test_unreadable_image_is_not_a_pass(self):
        self.assertIn("could not be opened", self.check(
            self.train, [self.row("e", 100, document="other.pdf", image="missing.png")], 2))

    def test_no_rows(self):
        self.check(self.train, [], 2)


@unittest.skipUnless(np is not None, "numpy is not installed")
class CheckAdapter(Case):
    def save(self, path, tensors, dtype="F32"):
        header, blob = {}, b""
        for name, value in tensors.items():
            if dtype == "BF16":
                raw = (value.astype("<f4").view("<u4") >> 16).astype("<u2").tobytes()
            else:
                raw = value.astype("<f4").tobytes()
            header[name] = {"dtype": dtype, "shape": list(value.shape), "data_offsets": [len(blob), len(blob) + len(raw)]}
            blob += raw
        head = json.dumps(header).encode()
        path.write_bytes(struct.pack("<Q", len(head)) + head + blob)

    def adapter(self, dead_vision=False, dtype="F32"):
        rng, tensors, base = np.random.default_rng(0), {}, {}
        for part in ("visual.blocks.0.attn.qkv", "language_model.layers.0.self_attn.q_proj"):
            stem = f"base_model.model.model.{part}"
            tensors[f"{stem}.lora_A.weight"] = rng.normal(size=(4, 32))
            tensors[f"{stem}.lora_B.weight"] = rng.normal(size=(24, 4)) * (0 if dead_vision and "visual" in part else 0.01)
            base[f"model.{part}.weight"] = rng.normal(size=(24, 32))
        folder, base_folder = self.dir / "adapter", self.dir / "base"
        folder.mkdir(exist_ok=True)
        base_folder.mkdir(exist_ok=True)
        self.save(folder / "adapter_model.safetensors", tensors, dtype)
        self.save(base_folder / "model.safetensors", base)
        (folder / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 8}))
        return folder, base_folder, tensors, base

    def test_good_and_the_numbers_are_right(self):
        folder, base_folder, tensors, base = self.adapter()
        out = self.run_script("check_adapter.py", folder, "--base", base_folder, "--expect", "visual=1", code=0)
        stem = "base_model.model.model.visual.blocks.0.attn.qkv"
        change = 2 * tensors[f"{stem}.lora_B.weight"] @ tensors[f"{stem}.lora_A.weight"]
        size, values = np.linalg.norm(change), np.linalg.svd(change, compute_uv=False)
        section = out.split("vision:")[1].split("\n\n")[0]
        self.assertIn(f"median {size:.4g}", section)
        self.assertIn(f"median {(values ** 2).sum() / values[0] ** 2:.2f} of 4", section)
        self.assertIn(f"{size / np.linalg.norm(base['model.visual.blocks.0.attn.qkv.weight']):.3%}", section)

    def test_bf16(self):
        self.run_script("check_adapter.py", self.adapter(dtype="BF16")[0], code=0)

    def test_vision_never_trained(self):
        out = self.run_script("check_adapter.py", self.adapter(dead_vision=True)[0], "--expect", "visual=1", code=1)
        self.assertIn("never trained", out)

    def test_vision_missing(self):
        self.run_script("check_adapter.py", self.adapter()[0], "--expect", "visual=2", code=1)

    def test_what_it_cannot_judge(self):
        folder = self.adapter()[0]
        config = folder / "adapter_config.json"
        for change in ({"init_lora_weights": "pissa"}, {"use_dora": True}, {"r": 8}, {"peft_type": "IA3"}):
            with self.subTest(change):
                config.write_text(json.dumps({"r": 4, "lora_alpha": 8, **change}))
                self.run_script("check_adapter.py", folder, code=2)
        config.write_text(json.dumps({"r": 4, "lora_alpha": 8}))
        weights = folder / "adapter_model.safetensors"
        weights.write_bytes(weights.read_bytes()[:-100])
        self.run_script("check_adapter.py", folder, code=2)

    def test_wrong_base(self):
        folder, base_folder, _, base = self.adapter()
        self.save(base_folder / "model.safetensors", {k: v[:, :16] for k, v in base.items()})
        self.run_script("check_adapter.py", folder, "--base", base_folder, code=2)


class CheckBatch(unittest.TestCase):
    settings = dict(eos_id=9, patch=16, merge=2, min_megapixels=1.5, max_length=50)

    def batch(self, grid=(1, 88, 68), labels=(-100, -100, 5, 6, 9)):
        return {"input_ids": [[1, 2, 5, 6, 9]], "labels": [list(labels)], "image_grid_thw": [list(grid)]}

    def test_good(self):
        describe_batch(self.batch(), **self.settings)

    def test_faults(self):
        for name, batch in {"small image": self.batch(grid=(1, 42, 32)), "cut answer": {**self.batch(labels=(-100, -100, 5, 6, 7)), "input_ids": [[1, 2, 5, 6, 7]]},
                            "nothing in the loss": self.batch(labels=(-100,) * 5)}.items():
            with self.subTest(name), self.assertRaises(AssertionError):
                describe_batch(batch, **self.settings)

    def test_loss_mask(self):
        padded = {"input_ids": [[1, 2, 6, 9, 9]], "attention_mask": [[1, 1, 1, 1, 0]], "labels": [[-100, -100, 6, 9, 9]]}
        partly = {"input_ids": [[1, 7, 5, 9]], "labels": [[1, -100, 5, 9]], "image_grid_thw": [[1, 88, 68]]}
        with self.assertRaisesRegex(AssertionError, "not masked"):
            describe_batch(partly, **self.settings)
        faults = {"not masked": self.batch(labels=(1, 2, 5, 6, 9)), "only one token is masked, so not masked": self.batch(labels=(-100, 2, 5, 6, 9)),
                  "differ": self.batch(labels=(-100, -100, 7, 6, 9)),
                  "two start tokens": {**self.batch(), "input_ids": [[1, 1, 5, 6, 9]]},
                  "padding": {**self.batch(), **padded}, "no images": {**self.batch(), "image_grid_thw": None}}
        for words, batch in faults.items():
            with self.subTest(words), self.assertRaisesRegex(AssertionError, words.split(", so ")[-1]):
                describe_batch(batch, **self.settings)

    def test_prompt_and_other_models(self):
        text = {"input_ids": [[1, 2, 5, 6, 9]], "labels": [[-100, -100, 5, 6, 9]], "attention_mask": [[2, 2, 2, 2, 2]]}
        describe_batch(text, eos_id=9, max_length=8, prompt_ids=[1, 2])
        describe_batch({**text, "labels": [[1, 2, 5, 6, 9]]}, eos_id=9, prompt_in_loss=True)
        for words, change in {"different prompts": {"prompt_ids": [1, 3]}, "the loss starts at": {"prompt_ids": [1, 2, 5]}}.items():
            with self.subTest(words), self.assertRaisesRegex(AssertionError, words):
                describe_batch(text, eos_id=9, **change)
        for batch in ({"input_features": [[0.1]], "labels": [[1]]}, {"input_ids": [[1, 2]]}):
            with self.assertRaisesRegex(AssertionError, "NOT CHECKED"):
                describe_batch(batch, eos_id=9)

    def test_as_a_command_it_checks_nothing(self):
        done = subprocess.run([sys.executable, str(HERE / "check_batch.py"), "x"], capture_output=True, text=True)
        self.assertEqual(done.returncode, 2)


class LaunchGate(Case):
    def setUp(self):
        super().setUp()
        self.config = {"optim": {"lr": 2e-4}, "seed": 1, "run_name": "b"}
        self.write("a.json", {"optim": {"lr": 2e-5}, "seed": 1, "run_name": "a"})
        self.write("b.json", self.config)
        for name in ("cheaper.txt", "ruler.txt", "shared.txt", "scores.txt"):
            (self.dir / name).write_text("result")
        self.sign()

    def write(self, name, data):
        (self.dir / name).write_text(json.dumps(data))

    def sign(self):
        line = self.gate("--fingerprint", code=0)
        for name in ("batch.txt", "rehearsal.txt"):
            (self.dir / name).write_text("log\nrealized image_tokens 1944\nrealized stop_token present\n" + line)

    def gate(self, *args, code, run="r1", drop=None, extra="", **swap):
        lines = {"id": run, "failure": "cells", "question": "Does 10x help?", "config": "b.json",
                 "parent_config": "a.json", "changed": ["optim.lr"], "ignore": ["run_name"],
                 "decide.win": "0.6: ship", "decide.lose": "below 0.5: stop", "decide.tie": "second seed",
                 "limit.usd": 5, "limit.hours": 2, "limit.enforced_by": "provider timeout",
                 "proof.cheaper": "cheaper.txt", "proof.ruler": "ruler.txt", "proof.batch": "batch.txt",
                 "proof.rehearsal": "rehearsal.txt", "intent.image_tokens": 1950, **{k.replace("__", "."): v for k, v in swap.items()}}
        card = self.dir / "card.toml"
        card.write_text("".join(f"{k} = {json.dumps(v)}\n" for k, v in lines.items() if k != drop) + extra)
        return self.run_script("launch_gate.py", card, *args, code=code)

    def launch(self, run, code=0, **more):
        return self.gate("--", sys.executable, "-c", "print('ran')", f"--config={self.dir / 'b.json'}",
                         run=run, code=code, **more)

    def test_good_card(self):
        self.assertIn("PASSED", self.gate(code=0))

    def test_empty_template_is_blocked(self):
        template = HERE.parent / "assets" / "run-card.toml"
        self.run_script("launch_gate.py", template, code=2)
        (self.dir / "c.toml").write_text(template.read_text().replace('config = "" ', 'config = "b.json"', 1))
        out = self.run_script("launch_gate.py", self.dir / "c.toml", code=1)
        self.assertGreaterEqual(out.count("BLOCKED"), 12)

    def test_each_field_is_needed(self):
        for name in ("id", "failure", "question", "parent_config", "changed", "decide.win", "decide.lose", "decide.tie",
                     "limit.usd", "limit.hours", "limit.enforced_by", "proof.cheaper", "proof.ruler", "proof.batch",
                     "proof.rehearsal"):
            with self.subTest(name):
                self.assertIn(name, self.gate(code=1, drop=name))

    def test_undeclared_change(self):
        self.write("b.json", {**self.config, "max_pixels": 262144})
        self.sign()
        self.assertIn("max_pixels", self.gate(code=1))
        self.assertIn("bundle_reason", self.gate(code=1, changed=["optim.lr", "max_pixels"]))
        self.gate(code=0, changed=["optim.lr", "max_pixels"], bundle_reason="they only work together")

    def test_proof_of_another_config(self):
        self.write("b.json", {"optim": {"lr": 1e-3}, "seed": 1, "run_name": "b"})
        self.assertEqual(self.gate(code=1).count("belongs to another config"), 2)

    def test_batch_is_compared_with_the_intent(self):
        self.assertIn("you meant 1950, but the batch had 336", self.shrunk(336))
        self.assertIn("intent is missing", self.gate(code=1, drop="intent.image_tokens"))
        self.assertIn("no line", self.gate(code=1, intent__prompt_tokens=900))
        self.gate(code=0, intent__stop_token="present")
        self.assertIn("you meant absent", self.gate(code=1, intent__stop_token="absent"))

    def shrunk(self, tokens):
        path = self.dir / "batch.txt"
        good = path.read_text()
        path.write_text(good.replace("1944", str(tokens)))
        out = self.gate(code=1)
        path.write_text(good)
        return out

    def test_batches_vary(self):
        path = self.dir / "batch.txt"
        path.write_text(path.read_text() + "\nrealized row_tokens 900\nrealized row_tokens 1050\nrealized row_tokens 1200\n")
        self.gate(code=0, intent__row_tokens=1000)
        self.gate(code=0, intent__row_tokens=[500, 1500])
        self.assertIn("1200", self.gate(code=1, intent__row_tokens=[500, 1100]))

    def test_same_plan_for_every_outcome(self):
        self.assertIn("decides nothing", self.gate(code=1, decide__win="go on 1", decide__lose="Go on 1.", decide__tie="go on 1!"))
        self.assertIn("needs a number", self.gate(code=1, decide__win="better: ship"))

    def test_options_cannot_override_the_config(self):
        run = [sys.executable, "-c", "print('ran')", f"--config={self.dir / 'b.json'}"]
        for more in (["--lr", "0.99"], ["optim.lr=0.99"], [f"--real={self.dir / 'a.json'}"]):
            with self.subTest(more):
                self.assertIn("launch command", self.gate("--", *run, *more, code=1))
        self.gate("--", *run, "--gpus=8", code=0, args=["--gpus=8"])

    def test_other_launchers(self):
        config, script = self.dir / "b.json", self.dir / "job.sh"
        self.gate("--", "bash", "-c", f"cat {config}", code=0)
        self.gate("--", "echo", "--config-dir", self.dir, "--config-name", "b", code=0, run="r2", args=["--config-dir"])
        script.write_text("cat b.json")
        self.gate("--", "true", script, code=0, run="r3", launcher="job.sh")
        script.write_text("cat other.json")
        self.gate("--", "true", script, code=1, run="r4", launcher="job.sh")

    def test_ignore_is_for_names_only(self):
        self.assertIn("can change the result", self.gate(code=1, changed=[], ignore=["optim.lr", "run_name"], repeat_reason="x"))

    def test_first_run_and_own_hardware(self):
        self.gate("--", "cat", self.dir / "b.json", code=0, parent_config="first", changed=[], limit__usd=0)
        self.assertIn("already has runs", self.gate(code=1, run="r2", parent_config="first", changed=[]))

    def test_changed_data_file_voids_the_proof(self):
        (self.dir / "train.jsonl").write_text("one")
        self.write("b.json", {**self.config, "data": [{"path": "train.jsonl"}]})
        self.sign()
        self.gate(code=0, changed=["optim.lr", "data"], bundle_reason="new file")
        (self.dir / "train.jsonl").write_text("two")
        self.assertIn("another config", self.gate(code=1, changed=["optim.lr", "data"], bundle_reason="new file"))

    def test_folders_share_one_record(self):
        (self.dir / ".git").mkdir()
        self.launch("r1")
        self.assertTrue((self.dir / "runs.jsonl").exists())
        for name in ("one", "two"):
            folder = self.dir / name
            folder.mkdir()
            for file in self.dir.iterdir():
                if file.is_file() and file.name != "runs.jsonl":
                    (folder / file.name).write_bytes(file.read_bytes())
        out = self.run_script("launch_gate.py", self.dir / "two" / "card.toml", code=1)
        self.assertIn("launched before", out)

    def test_a_sweep_counts_as_one_arm(self):
        for run in ("r1", "r2", "r3", "r4", "r5"):
            self.launch(run, sweep="lr")
        for run in ("r1", "r2", "r3", "r4", "r5"):
            self.gate("--close", "tie", "--evidence", self.dir / "scores.txt", run=run, code=0)
        for run in ("r6", "r7"):
            self.launch(run)
        for run in ("r6", "r7"):
            self.gate("--close", "lose", "--evidence", self.dir / "scores.txt", run=run, code=0)
        self.assertIn("shared.causes", self.launch("r8", code=1))

    def test_command_must_use_the_config(self):
        self.assertIn("doesn't name", self.gate("--", "true", code=1))
        self.assertIn("PASSED", self.launch("r1"))
        self.assertIn("launched before", self.launch("r1", code=1))

    def test_fourth_arm_needs_a_test_of_the_shared_cause(self):
        for run in ("r1", "r2", "r3"):
            self.launch(run)
        self.assertIn("no result for", self.launch("r4", code=1))
        for run in ("r1", "r2", "r3"):
            self.gate("--close", "lose", "--evidence", self.dir / "scores.txt", run=run, code=0)
        self.assertIn("shared.causes", self.launch("r4", code=1))
        self.launch("r4", code=1, shared__causes=["image size", "Image size"], shared__test="shared.txt")
        self.launch("r4", code=1, shared__causes=["image size", "labels"], shared__test="missing.txt")
        self.launch("r4", shared__causes=["image size", "labels"], shared__test="shared.txt")
        self.gate("--close", "lose", "--evidence", self.dir / "scores.txt", run="r4", code=0)
        again = self.launch("r5", code=1, shared__causes=["image size", "labels"], shared__test="shared.txt")
        self.assertIn("already justified", again)

    def test_win_and_void_reset_the_count(self):
        for run, outcome in (("r1", "lose"), ("r2", "lose"), ("r3", "win"), ("r4", "void"), ("r5", "tie"), ("r6", "lose")):
            self.launch(run)
            self.gate("--close", outcome, "--evidence", self.dir / "scores.txt", run=run, code=0)
        self.launch("r7")

    def test_close_needs_evidence_and_a_launch(self):
        self.gate("--close", "win", "--evidence", self.dir / "scores.txt", code=2)
        self.launch("r1")
        self.gate("--close", "win", code=1)

    def test_failed_command_passes_its_code_on(self):
        self.gate("--", sys.executable, "-c", "import sys; sys.exit(7)", self.dir / "b.json", code=7)


if __name__ == "__main__":
    unittest.main()
