#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.9"
# dependencies = ["numpy"]
# ///
"""Check that a LoRA adapter trained the layers you meant, and measure how far it moved the model.

    uv run check_adapter.py adapter_folder --expect "visual=96" --expect "language_model=252"
    uv run check_adapter.py adapter_folder --base base_model_folder

--expect NAME=COUNT: at least COUNT trained modules must have NAME in their tensor name.
Reads .safetensors files directly. Supports standard LoRA and rsLoRA with one rank and one alpha.
Exit codes: 0 passed, 1 a check failed, 2 the adapter could not be read.
"""
import argparse
import json
import math
import pathlib
import re
import struct
import sys

try:
    import numpy as np
except ImportError:
    np = None

A = re.compile(r"\.lora_A(\.[^.]+)?\.weight$")
TYPES = {"F64": "<f8", "F32": "<f4", "F16": "<f2"}


def stop(message):
    print(f"CANNOT CHECK: {message}")
    sys.exit(2)


class Weights:
    def __init__(self, path):
        path = pathlib.Path(path)
        if not path.exists():
            stop(f"{path} does not exist. Give a local folder, not a Hub name")
        files = sorted(path.glob("*.safetensors")) if path.is_dir() else [path]
        self.where = {}
        for file in files:
            length = file.stat().st_size
            with open(file, "rb") as handle:
                size = struct.unpack("<Q", handle.read(8).ljust(8, b"\0"))[0]
                if not 0 < size <= length - 8:
                    stop(f"{file} is not a complete .safetensors file (a Git LFS pointer or a cut download?)")
                header = json.loads(handle.read(size))
            if any(8 + size + info["data_offsets"][1] > length for name, info in header.items() if name != "__metadata__"):
                stop(f"{file} is cut off: its header lists more data than the file holds")
            for name, info in header.items():
                if name != "__metadata__":
                    self.where[name] = (file, 8 + size + info["data_offsets"][0], info)
        if not self.where:
            stop(f"no .safetensors tensors in {path}")

    def get(self, name):
        file, start, info = self.where[name]
        count = math.prod(info["shape"])
        if info["dtype"] == "BF16":
            raw = np.fromfile(file, "<u2", count, offset=start).astype("<u4") << 16
            return raw.view("<f4").reshape(info["shape"])
        if info["dtype"] not in TYPES:
            stop(f"{name} has the type {info['dtype']}, which this script does not read")
        return np.fromfile(file, TYPES[info["dtype"]], count, offset=start).reshape(info["shape"])


def short(name):
    """Drop the wrappers that differ between a checkpoint on disk and the loaded model."""
    return re.sub(r"^(base_model\.model\.)?(model\.)*(language_model\.)?(model\.)?", "", name)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("adapter")
    parser.add_argument("--base", help="base model folder, to compare the change with the original weights")
    parser.add_argument("--expect", action="append", default=[], metavar="NAME=COUNT")
    args = parser.parse_args()

    adapter = Weights(args.adapter)
    folder = pathlib.Path(args.adapter)
    if np is None:
        stop("numpy is not installed. Run this file with: uv run check_adapter.py ...")
    config_path = (folder if folder.is_dir() else folder.parent) / "adapter_config.json"
    if not config_path.exists():
        stop(f"{config_path} is missing, so the scale of the adapter is unknown")
    config = json.loads(config_path.read_text())
    if config.get("peft_type", "LORA") != "LORA":
        stop(f"this is a {config['peft_type']} adapter, not LoRA")
    start = config.get("init_lora_weights", True)
    if start is False or str(start).lower() not in ("true", "gaussian", "eva"):
        stop(f"init_lora_weights is {start!r}, so lora_B was not zero before training and can't prove that a layer trained")
    if config.get("rank_pattern") or config.get("alpha_pattern") or config.get("use_dora"):
        stop("this adapter uses per-module ranks or DoRA, which this script does not support")
    scale = config["lora_alpha"] / (math.sqrt(config["r"]) if config.get("use_rslora") else config["r"])

    base, base_names = None, {}
    if args.base:
        base = Weights(args.base)
        base_names = {short(name): name for name in base.where}

    modules = []
    for name in sorted(adapter.where):
        if not A.search(name):
            continue
        partner = name.replace("lora_A", "lora_B")
        if partner not in adapter.where:
            stop(f"{name} has no lora_B")
        if 0 in adapter.where[name][2]["shape"] + adapter.where[partner][2]["shape"]:
            stop(f"{name} or its lora_B is empty. DeepSpeed ZeRO saves this when the weights were not gathered")
        a = adapter.get(name).astype("f8").reshape(adapter.where[name][2]["shape"][0], -1)
        if a.shape[0] != config["r"]:
            stop(f"{name} has rank {a.shape[0]}, but adapter_config.json says {config['r']}")
        b = adapter.get(partner).astype("f8")
        b = b.reshape(b.shape[0], -1)
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            stop(f"{name} holds a value that is not finite")
        # The nonzero eigenvalues of (B'B)(AA') are the squared singular values of BA.
        energy = np.clip(np.linalg.eigvals((b.T @ b) @ (a @ a.T)).real, 0, None)
        total, top = float(energy.sum()), float(energy.max())
        module = {"name": A.sub("", name), "zero": total == 0, "norm": scale * math.sqrt(total),
                  "stable_rank": total / top if top > 0 else 0.0, "relative": None}
        if base:
            match = base_names.get(short(module["name"] + ".weight"))
            if not match and module["name"].endswith("lm_head"):  # tied: the checkpoint stores the embedding only
                match = base_names.get("embed_tokens.weight")
            if match:
                if math.prod(base.where[match][2]["shape"]) != b.shape[0] * a.shape[1]:
                    stop(f"{match} has shape {base.where[match][2]['shape']}, which does not fit {module['name']}. Wrong base model?")
                module["relative"] = module["norm"] / float(np.linalg.norm(base.get(match).astype("f8")))
        modules.append(module)
    if not modules:
        stop("no lora_A tensors found")

    groups = {}
    for module in modules:
        groups.setdefault("vision" if re.search(r"visual|vision", module["name"]) else "language or other", []).append(module)
    for name, members in groups.items():
        live = [m for m in members if not m["zero"]]
        print(f"{name}: {len(live)} of {len(members)} modules changed")
        if live:
            print(f"  size of the applied change   median {np.median([m['norm'] for m in live]):.4g}, "
                  f"largest {max(m['norm'] for m in live):.4g}")
            print(f"  stable rank                  median {np.median([m['stable_rank'] for m in live]):.2f} of {config['r']}")
            relative = [m["relative"] for m in live if m["relative"] is not None]
            if relative:
                print(f"  change relative to the base  median {np.median(relative):.3%}, largest {max(relative):.3%}"
                      f"  ({len(relative)} of {len(live)} modules matched)")
    failures = []
    dead = [m["name"] for m in modules if m["zero"]]
    if dead:
        failures.append(f"{len(dead)} modules never trained, for example {dead[0]}")
    for item in args.expect:
        word, _, count = item.rpartition("=")
        if not word or not count.isdigit():
            stop(f"--expect {item!r} is not NAME=COUNT")
        trained = sum(word in m["name"] and not m["zero"] for m in modules)
        if trained < int(count):
            failures.append(f"expected {count} trained modules with {word!r} in the name, found {trained}")
    unmatched = [m["name"] for m in modules if m["relative"] is None]
    if base and unmatched:
        failures.append(f"{len(unmatched)} of {len(modules)} modules matched no base tensor, for example {unmatched[0]}")
    ignored = [n for n in adapter.where if ".lora_A" not in n and ".lora_B" not in n]
    if ignored:
        print(f"NOT CHECKED: {len(ignored)} other tensors in the file (modules_to_save, embeddings or new tokens), for example {ignored[0]}")

    print("\nA nonzero lora_B proves that gradients arrived. It does not prove that the change is large enough to matter.")
    if failures:
        print("FAIL")
        for failure in failures:
            print(f"  - {failure}")
        sys.exit(1)
    print(f"PASS on {len(modules)} modules")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        print(f"CANNOT CHECK: {type(error).__name__}: {error}")
        sys.exit(2)
