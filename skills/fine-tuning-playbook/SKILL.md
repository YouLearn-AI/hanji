---
name: fine-tuning-playbook
description: Plans, runs and judges model fine-tuning with coding agents, so that cheap checks come before paid runs. Covers whether to train at all, prompt and serving fixes, choosing a base model, eval sets and noise, checking real training batches, learning rate and batch size, building training data, DPO and GRPO, launch checks, and reading results. Use when someone wants to fine-tune, train a LoRA, or improve a model, when planning the next experiment or a sweep, before launching an SFT, DPO, GRPO or eval job, when building or auditing training data, when a score jumps, drops or stays flat over several runs, when loss looks healthy but output is bad, when a model loops or stops early, or when deciding to ship, reject, retrain or stop. Not for trainer API syntax.
---

# Fine-tuning playbook

A training run is the most expensive way to ask a question. Before each one, ask what cheaper check could give the same answer.

Starting another run is easy for an agent. Doubting what all the runs have in common is your job too.

The rules come from about 130 experiments on one 4B vision-language model, and from published work where a reference says so. The numbers in the references are examples, so never quote them as expected results.

## Fit the checks to the job

The checks must cost much less than the run they protect. When the person has a sound plan, their own evidence covers these steps, and the run is small, say so and go ahead.

- **Run under about $20 or one hour:** do the free checks, a smoke run of a few steps, and the run itself. Skip the rented rehearsal, the outside review and the second seed until you want to ship the result.
- **Run over about $500 or many machines:** test learning rates on 10 to 20% of the steps first. Keep full-length repeats for the final choice.
- **Hosted training service:** you can't see the batch. Check the uploaded file, its token counts and its prompt, and run the smallest job the service allows. Write "not visible" where a proof can't exist, and tell the person.
- **Classifier, embedding or speech model:** replace the prompt checks with input checks (resolution, sample rate, normalisation, label map), the decision threshold and a pretrained baseline.

## Start here

| Situation | Go to |
|---|---|
| "Let's fine-tune", or a new capability | Step 1 |
| A result arrived, good or bad | [Judge a result](#judge-a-result) |
| Several runs changed nothing | [Stop and change direction](#stop-and-change-direction) |
| A job is ready to launch | Step 5, then the [launch gate](#launch-gate) |

Skip a step only when a file already proves it for the current model, prompt and test set. Name the file.

## The order of work

### 1. Frame it with the person

These answers belong to a person, so ask, and write them down:

- What counts as a correct output? Settle unclear cases with real examples, before anyone writes labels.
- How often does the failure happen in real use, and what does it cost? If nobody knows, measure that first. A rare failure that never reaches a user needs a guard, not a training run.
- Which losses elsewhere are acceptable in exchange?
- What is the spending limit, and what result ends the project?
- If this works, would you run it? Ask before you build a second model, server or pipeline.

Then search the run record, old reports and other git branches for the same failure. The experiment may already exist.

### 2. Build the ruler before the race

- Score known answers: perfect, half, empty, wrong item, and invented text where the right answer is empty (`check_scorer.py`).
- Score the model in use today as the first row. Take the prompt and settings from the running service, never from the test file. Test files often carry an old prompt.
- Give every score a fingerprint: weights, prompt, input size, output token limit, decoding settings, answer-key version. Refuse to compare two scores when anything but the tested change differs.
- Score that model against itself on a small part. If two runs give identical output, one run per side is enough. If not, use three or more. A difference smaller than this spread means nothing (`compare_runs.py`).
- Count independent sources (documents, customers, templates), not rows. Split train and test by source, and test for overlap by content (`check_overlap.py`).
- Open the answer key wherever every model fails, and wherever one source owns most of a metric.
- Score real inputs the way production builds them. A list made from the labels leaves out the hard empty cases.
- Report invented content, the required format, and a small fixed set of general and safety prompts apart from the headline score. A tie there can hide all three.
- If a model is the judge, pin its version, swap the order of the answers, and add a long wrong answer to the known answers.
- Save every raw output. A corrected scorer then costs nothing to apply.

### 3. Find where the ability is lost

Take 20 to 40 real failures. Work down, and stop at the first cause that explains them.

| Lost where | Cheapest check | Fix |
|---|---|---|
| Never asked | Send the exact production prompt. Then add one plain instruction | Prompt |
| Never arrived | Print the final request and the real input size | Serving |
| Broken afterwards | Score raw output beside final output | Your code |
| Scored wrong | Read the answer key next to the input | Answer key |
| Damaged by training | Run the untrained base on the same items | Recipe or data |
| Known but not chosen | Sample ten times or more. Is it right sometimes? | Preference training |
| Never taught | Search the training rows for this case | Data |
| Taught, still absent | Step 6 first, then more data | Recipe |
| Beyond this model | Try other models on the same items | Base model or a specialist |

Then compute the ceiling: replace this one stage with the correct answer and score the whole system. If a perfect fix gains almost nothing, stop here.

A probe can show that a skill is there. It can't show that training would fail to add it. Use a failed probe to order the work, not to close an option.

### 4. Use what needs no training

Try these on the same test, before the first run: a better prompt, larger or cleaner input, a plain rule that converts the output, other base models, an existing specialist beside your model, and a blend of checkpoints that you already have. Put at least three of them in one table with their scores.

Score each one on the whole test set, not only on the failure it targets. A prompt can cure the symptom and break everything else. Compare a blend with its best single ingredient. The best option that survives is your baseline.

### 5. Prove the pipe

- Decode one real batch from the real trainer. Check input size, prompt, loss mask, stop token and cut-off rows (`check_batch.py`, with the tokenizer and the token ids that the server sends). Settings files don't count as proof.
- Compare the batch with the value that you mean, not with the library's default. A check against the wrong default passes. Make each critical setting required, so that leaving it out is an error.
- Training, testing and production must send the same prompt and the same input size.
- Rehearse about 20 steps with the real launcher, the real number of GPUs and a bare machine: load, train, save, upload, reload, generate, score, shut down.
- Count and hash files on the machine that receives them.
- Check that the intended layers changed (`check_adapter.py` for LoRA; for full fine-tuning, compare a few weights with the base). Log the gradient norm and skipped steps.
- Print GPUs x batch x accumulation, the number of optimizer updates and the learning rate at the start, middle and end. More GPUs change all of them.
- Give the trainer, the exported weights and the server the same five inputs. The outputs must match.
- Known library traps: [references/common-traps.md](references/common-traps.md).
- Upload weights inside the training job, before any analysis.
- Put the time and cost limit outside the job and outside the agent.

### 6. Recipe before data

First fix the input size. Then keep the data fixed, and test the learning rate: about 1x, 3x and 10x for LoRA, about 0.3x, 1x and 3x for full fine-tuning. Use the full length of a real run when you can afford it. Repeat the best one with a second seed if the gain is close to the noise, or before you ship. Judge by output on held-out items, not by training loss.

An old negative result expires when the input size, data or library changes. Test it again before you call it a rule. Never call the remaining failures a "hard core" that needs new data until this step is done.

Generate from checkpoints at about 20%, 90% and 100% of the steps. Some faults show only near the end, and on small data the best checkpoint is often not the last.

### 7. Change data in small, single steps

- Repair rows that contradict each other or the answer key before you add rows.
- Draw 20 or more finished rows on their input and look, including rows that no check flagged. Use rows from the very end of the pipeline.
- List the kinds of answer that the model must give, such as empty, refusal, long and rare. Print the row count of each. A zero is a finding.
- Log what each filter removes, by type. A filter may reject a whole item. It must never edit only the answer.
- Train one new slice at a time from the base model. Compare with a control of the same size.
- Add close neighbours of each new case. Examples of "don't answer" need matching examples of "do answer".
- Count the share of trained tokens, not rows.
- Compare the new file with the old one before training: `check_targets.py --old old.jsonl --lane-field source`.

### 8. Preference training and RL come last

Use them when the model sometimes gives the right answer and sometimes doesn't. If it never does, there is nothing to reinforce. Read the pairs, or the reward's top picks, by eye first. Include pairs for behaviour that must stay, such as empty answers. Start with one or two passes, save early checkpoints, and test every skill that is not in the pairs. Details: [references/loops-and-rl.md](references/loops-and-rl.md).

## Launch gate

Copy `assets/run-card.toml`, fill it in, and launch through the gate:

```
python scripts/launch_gate.py card.toml -- <your training command>
```

It compares the two configs itself, and compares a real batch with what you meant. It blocks an undeclared change, an option that overrides the config, missing or outdated proof, and a card with the same next step for every outcome. It also blocks a fourth run on one failure until you test what the first three shared. A planned sweep counts as one run. Don't edit the gate or fake a proof to pass it. If a rule doesn't fit, tell the person.

For each open experiment, write its cost and the result that would end the idea. Run the cheapest one that can end an idea first. Run large surveys in stages, and stop when an early stage already answers the question.

## Stop and change direction

When one of these happens, stop launching. "Think again" is not enough: name two other explanations and test the cheaper one.

| Signal | Suspect first |
|---|---|
| Three runs, no clear gain | Something they share: input size, prompt, labels, learning rate, test set |
| Every model fails the same items | The answer key or the scorer |
| The trained model is worse than the untrained one | The setup, not the idea |
| Loss is fine, output is bad | Loss mask, stop token, library version, prompt |
| A large jump, up or down | Prompt, output limit, scorer version, overlap, wrong baseline |
| A gain on the target and a loss elsewhere | Too large a share, or missing neighbours |
| You fixed this before | The old path can still run: another branch, launcher or old checkout |
| A check named a fault, and someone waived it | That fault. Only a person may waive it, in writing |
| A stop rule fired | Stop. An override makes the rest exploratory, never proof |
| Reviews of one plan keep finding serious faults | The plan is too large. Split it, and launch the smallest part |

## Judge a result

Check in this order. Always finish the first five, because one fault can hide another: scorer, prompt, real input, your own code, overlap, noise, data, recipe, model.

1. State the claim in one line: weights, prompt, test items, metric, number of runs.
2. List what differs between the two sides. If more than one thing differs, the result can't name a cause.
3. Repeat the runs as step 2 says, in the mode you ship, and compare by source with `compare_runs.py`. A small gain from a new recipe also needs a second training seed.
4. Read the items that moved most, in both directions.
5. Before you call a win real, show the fingerprints of both sides, the overlap result, the five largest gains, and a score on a second real test set.

```
Claim:       what was said to have changed
Verdict:     REAL / ARTIFACT / NOT RESOLVED
Cause:       only if changing that one thing moved the result back. Otherwise "best guess"
Numbers:     difference, interval, items, independent sources, runs and seeds per side
Not checked: what could still change the verdict
Next:        the cheapest step that could change the decision, and its cost
```

- **REAL** needs the first five checks clean and a clear difference. **NOT RESOLVED** covers everything inside the noise. A tie on a small test doesn't prove that nothing broke.
- Never move a limit after you see the number.
- Close with the exact scope: "this recipe, this data, this input size, one seed". One failed run is not "X doesn't work". Reopen it only with a new fact, and say now which fact that would be.
- Compare with what is live today, not with the goal. Ship a clear improvement, then continue.

## People and agents

- **People decide** what correct means, which trades are acceptable, the spending limit, when to stop, and what goes live. Show them real outputs, not only averages.
- **Agents do** the checks, probes, rescoring, launches inside the limit, and the search for errors. Don't stop to ask about free, reversible work.
- For a new pipeline, an expensive run or a model about to ship, ask a fresh agent to prove you wrong. Give it the exact files that will run.
- Whoever writes a check must not be the only one who tests it. Ask another agent to get a bad run past it, at the real number of workers.
- Before you kill a silent job, look at the machine. The reporting channel may be what broke.
- State in each brief which data may leave the company, and to whom.
- When a written rule is broken twice, turn it into a check in the path that every run must use.
- For rules that every session sees, paste [assets/agents-block.md](assets/agents-block.md) into your AGENTS.md or CLAUDE.md.
- More: [references/coding-agents.md](references/coding-agents.md).

## References and scripts

Read only the file you need.

- [measurement.md](references/measurement.md): scorers, overlap, noise, small tests, changed answer keys
- [inputs.md](references/inputs.md): prompts, input size, healthy loss with bad output, layers that never trained, learning rate
- [data.md](references/data.md): labels, slices, filters, synthetic data
- [serving.md](references/serving.md): post-processing, speed, precision, cost
- [loops-and-rl.md](references/loops-and-rl.md): repetition, DPO, GRPO
- [common-traps.md](references/common-traps.md): chat templates, padding, truncation, packing, batch size, export, judges
- [waste.md](references/waste.md): where runs and money were lost, and the cheap check for each

Run the scripts, there is no need to read them. Each has `--help`, except `check_batch.py`, which you import. Exit 1 means a fault and 2 means "could not check". Both block. Exit 0 from `compare_runs.py` is not a pass by itself, so read its verdict line. Read every `NOT CHECKED` line as well.
