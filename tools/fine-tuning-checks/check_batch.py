"""Describe a batch after the collator, which is what the model really trains on.

Works with generative models: input_ids and labels, with or without Qwen-VL images (image_grid_thw).
Classifiers and speech models have other batches. Print their input shape, sample rate and labels yourself.

    from check_batch import describe_batch
    batch = next(iter(trainer.get_train_dataloader()))
    describe_batch(batch, eos_id=tokenizer.convert_tokens_to_ids("<|im_end|>"),
                   patch=16, merge=2, min_megapixels=1.5, max_length=8192)

Pass tokenizer=tokenizer as well, and read the text it prints: the prompt, and what is in the loss.
Pass prompt_ids (the token ids that the server sends for the first row) to prove that the prompts are equal.
Pass prompt_in_loss=True only if you train on the prompt on purpose.
patch and merge are in the image processor's config (Qwen3-VL: 16 and 2; Qwen2.5-VL: 14 and 2). Text needs neither.
Pass the numbers that you mean, not the ones in the config: a check against a wrong default passes.
Raises AssertionError when the batch is not what you asked for. Print a few batches, not one.
A good batch ends with "realized ..." lines (medians). Compare them with the values that you meant, not with the config.
"""
from statistics import median


def rows_of(value):
    return value.tolist() if hasattr(value, "tolist") else [list(row) for row in value]


def describe_batch(batch, eos_id, patch=None, merge=None, min_megapixels=None, max_length=None, tokenizer=None,
                   prompt_ids=None, prompt_in_loss=False):
    problems = []
    if "input_ids" not in batch or "labels" not in batch or getattr(batch["labels"], "ndim", 2) != 2:
        raise AssertionError("NOT CHECKED: this batch has no token rows with token labels. Print its inputs and labels yourself")
    labels, ids = rows_of(batch["labels"]), rows_of(batch["input_ids"])
    if not labels or not ids:
        raise AssertionError("the batch has no rows")
    sizes, lengths = [], []
    grids = rows_of(batch["image_grid_thw"]) if batch.get("image_grid_thw") is not None else []
    if grids and not (patch and merge):
        raise AssertionError("NOT CHECKED: the batch has images. Pass patch and merge")
    if grids:
        print(f"{len(grids)} images for {len(ids)} rows")
        for number, (frames, height, width) in enumerate(grids):
            megapixels = height * patch * width * patch / 1e6
            sizes.append((frames * height * width // merge ** 2, megapixels))
            print(f"image {number}: {width * patch} x {height * patch} px, {megapixels:.2f} megapixels, "
                  f"{frames * height * width // merge ** 2} image tokens")
            if min_megapixels and megapixels < min_megapixels:
                problems.append(f"image {number} has {megapixels:.2f} megapixels, not {min_megapixels}")
    elif min_megapixels:
        problems.append("the batch has no images")
    mask = rows_of(batch["attention_mask"]) if batch.get("attention_mask") is not None else [[1] * len(r) for r in ids]
    for number, (row, label, used) in enumerate(zip(ids, labels, mask)):
        used = [1 if use else 0 for use in used]  # packed rows number their parts 1, 2, 3
        length = sum(used)
        lengths.append(length)
        trained = [token for token, use in zip(label, used) if token != -100 and use]
        if any(token != -100 and not use for token, use in zip(label, used)):
            problems.append(f"row {number} has padding in the loss")
        if any(token not in (-100, real) for token, real in zip(label, row)):
            problems.append(f"row {number} has labels that differ from its input tokens")
        first = next((i for i, (token, use) in enumerate(zip(label, used)) if use and token != -100), None)
        start = next((i for i, use in enumerate(used) if use), 0)
        real_ids = [token for token, use in zip(row, used) if use]
        if first is not None and first - start < 2 and not prompt_in_loss:
            problems.append(f"row {number} has its first tokens in the loss, so the prompt is not masked")
        if len(real_ids) > 1 and real_ids[0] == real_ids[1]:
            problems.append(f"row {number} starts with the same token twice, probably two start tokens")
        if prompt_ids is not None and number == 0:
            wanted = list(prompt_ids)
            if real_ids[:len(wanted)] != wanted:
                problems.append("row 0 does not start with prompt_ids, so training and serving send different prompts")
            elif first is not None and first - start != len(wanted) and not prompt_in_loss:
                problems.append(f"row 0: the loss starts at token {first - start}, but the prompt has {len(wanted)} tokens")
        if tokenizer is not None:
            print(f"row {number} NOT in the loss: ...{tokenizer.decode(real_ids[:max((first or 0) - start, 0)])[-300:]!r}")
            text = tokenizer.decode(trained)
            print(f"row {number} in the loss: {text[:200]!r} ... {text[-100:]!r}")
        print(f"row {number}: {length} tokens, {len(trained)} in the loss ({len(trained) / max(length, 1):.0%})")
        if not trained:
            problems.append(f"row {number} has nothing in the loss")
        elif eos_id not in trained[-3:]:
            problems.append(f"row {number} does not end with the stop token, so it was probably cut")
        if max_length and length >= max_length:
            problems.append(f"row {number} fills the length limit, so it was probably cut")
    if problems:
        raise AssertionError("; ".join(problems))
    if sizes:
        print(f"realized image_tokens {median(tokens for tokens, _ in sizes):g}")
        print(f"realized megapixels {median(size for _, size in sizes):.2f}")
    print(f"realized row_tokens {median(lengths):g}")
    print("realized stop_token present")
    if tokenizer is None and prompt_ids is None:
        print("NOT CHECKED: the prompt. Pass tokenizer to read it, or prompt_ids to compare it")


if __name__ == "__main__":
    import sys

    print(__doc__)
    print("NOTHING CHECKED: import describe_batch in your training script. This file is not a command.")
    sys.exit(2)
