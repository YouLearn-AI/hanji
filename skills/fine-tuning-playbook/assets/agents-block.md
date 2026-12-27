## Model training rules

Paste this block into AGENTS.md or CLAUDE.md. The full playbook is the `fine-tuning-playbook` skill.

- Load the `fine-tuning-playbook` skill before you plan, launch or judge any training or eval run.
- Before a paid run, try the checks that need no training on 20 real failures: the exact production input, one added instruction, and the untrained base model.
- Launch paid runs through `launch_gate.py` with a filled run card. Don't edit the gate or fake a proof. If it doesn't fit, ask.
- Trust the decoded batch, not the config file. Compare it with the value we mean, not with a default.
- Test a few learning rates before you ask for more data.
- Never train on test data. Split by source document or customer, and check overlap by content.
- A difference smaller than the model's own run-to-run difference is not a result.
- Three runs on one problem without a win: stop, name what they share, and test that.
- Upload weights before analysis. Every machine has an outside time limit.
- Ask a person about: what correct means, trade-offs, a higher spending limit, going live.
