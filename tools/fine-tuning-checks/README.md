# Fine-tuning checks

Small scripts to run before you pay for a training run, or before you trust a score. They come from [our lessons](../../docs/fine-tuning-lessons.md).

They need Python 3.9 or later. Only `check_adapter.py` needs numpy. Each has `--help`, except `check_batch.py`, which you import in your training script.

| Script | Question it answers |
|---|---|
| `check_overlap.py` | Are test items in the training data under another name or number? (Identical image files only, not look-alikes) |
| `check_batch.py` | What input size, length and loss mask did the model really get? |
| `check_scorer.py` | Does the scorer rank known answers correctly? |
| `check_targets.py` | Do the final training rows have the right types, prompts, boxes, lengths and empty answers? What changed since the last file? |
| `check_adapter.py` | Did the layers I meant to train change, and by how much? |
| `compare_runs.py` | Is this difference larger than the noise between repeat runs and between documents? |

Exit 0 means no fault found, 1 means a fault, and 2 means "could not check". Read every `NOT CHECKED` line, and the verdict line of `compare_runs.py`.

Tests: `uv run --with numpy python tools/fine-tuning-checks/test_scripts.py`
