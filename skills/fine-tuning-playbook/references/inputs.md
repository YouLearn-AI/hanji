# Inputs: what the model really received

> The numbers come from one project, a 4B document-reading model. Use them to see what a fault looks like, not to predict a result. If you cite one, say "in one project".

- [Prompt mismatch](#prompt-mismatch)
- [Try the prompt before the data](#try-the-prompt-before-the-data)
- [Image size](#image-size)
- [One bug can hide another](#one-bug-can-hide-another)
- [Healthy loss, broken model](#healthy-loss-broken-model)
- [Layers that never trained](#layers-that-never-trained)
- [Recipe settings](#recipe-settings)

## Prompt mismatch

**Symptom.** A new model's checkbox F1 was 0.2113 against 0.7378 for the current one. The interval was far from zero.
**Wrong explanation.** Multi-GPU training had broken it.
**Cause.** The test sent the candidate an old 375-character prompt. The baseline's saved outputs came from the 5,971-character production prompt. With matching prompts the same weights scored 0.7654 against 0.7439, a tie (21 pages).

It came back in a comparison with outside systems. Six test sets sent our model the old prompt, and two more used another wrong one. On 96 dense pages, the production prompt took our text F1 from 0.596 to 0.812 and looping pages from 24 to 3. The other systems had 46 wins, counted per metric and test set. Fourteen disappeared, 32 stayed, and four new ones appeared.

*Check:*

- Log the final request body, not the config. Compare a hash of the full prompt, including the image marker and system text, across training, testing and production.
- Do this for every model, starting with your own.
- Test sets often carry a prompt inside each row. Look there first.
- Re-run the baseline when the prompt changes. Saved outputs belong to the old prompt.
- A wrong prompt can also flatter a model. One metric moved by +0.377 and another by -0.055 when the prompt was corrected.

A census later found that none of the 20 test sets that carry a prompt had the production one.

## Try the prompt before the data

A trained candidate scored 0.317 on checkboxes with the short test prompt, which never mentioned them. With one instruction that asked for checkboxes, the same weights scored 0.774 (23 pages, one run). The training answers already held the marks, so this shows a skill that nobody had asked for. It doesn't show that the data was useless. A full retrain with all the new data and the same instruction reached 0.777.

Expect less on a broader test. On an 82-page set, a prompt change was worth about 0.18. Looping pages also went from 6 to 13 of 731.

**Score the prompt on everything, not only on its target.** A "one record per crop" prompt gave exactly one record on 94% of crops, up from 33%. On 47 pages, text F1 fell from 0.875 to 0.554 and checkbox F1 from 0.458 to 0.082. It was withdrawn on the same day.

**Before you trust a failed prompt test,** check that the model still follows a new instruction at all. Heavy fine-tuning on one prompt can remove that.

Position can matter. In one test, a rule about empty pages changed 0 of 78 blank pages at the end of the prompt and 63 of 78 at the top. A later full prompt with such a rule at the top left the same model at 1 of 78. Three related prompts, two of which held this rule at the top, lost 2 to 4 points of recall on sparse pages.

This is not a law. 55 prompt variants failed to bring out strikethrough marks that the model never wrote.

## Image size

**Symptom.** None. The config said 2 megapixels and training ran without an error.
**Cause.** The vision collator in the training library had its own default and capped width at 512 pixels. A full page became 336 image tokens instead of about 1,950. That is about 0.34 megapixels. In the one training set that was measured, it shrank 22,669 of 22,692 rows. Every full-page run on this trainer had the same cap for about two months. The library printed a log line about it.

*Check:* `check_batch.py` on the batch that the trainer yields. Do it for each new launcher.

**The first guard approved the fault.** It was added on the day of the discovery, and it compared the batch with the library's silent default. Shrunk batches passed, and about 14 more runs trained at 512 pixels. Compare with the number that a person means, and make the setting required. `launch_gate.py` does this with the `[intent]` table.

**Serving has the same fault.** Production had rendered pages at about 0.5 megapixels, and tests used about 1. Sending about 1 megapixel to the same weights raised F1 on numbers from 0.908 to 0.960, on 100 pages with many numbers.

**Bigger was not better everywhere.** In one controlled test (one corpus, one seed), real 2 megapixels against 512 pixels gave +0.142 on table score (TEDS, 47 pages), -0.038 on sparse pages and -0.032 on degraded pages (text F1). The middle step, 1 megapixel, was worse than 512 pixels on tables by 0.102. That model was not adopted. In a later pair with more tests, the real size gave 33 clear improvements and 12 regressions. A later 2-megapixel run on repaired data went to production.

## One bug can hide another

At 512 pixels, none of 13,340 rows was over the 8,192-token limit. At the real size, 72 were, and 57 of them were dense financial tables, the pages the change was meant to help. A silent cut would have removed their endings.

*Do this:* when you fix an input bug, count lengths, masks and stop tokens again. Never cut a row that is too long. Raise the token limit if memory allows. If not, drop the row, and report how many you dropped and of which kind.

## Healthy loss, broken model

**Symptom.** Training loss fell normally. Generated box coordinates were garbage.
**Wrong explanation.** The new labels were the main cause. There was even a clean dose curve.
**Cause.** Mainly the environment. Old, known-good data also broke on one bundle of machine and library versions (3 runs of 3), and trained cleanly on another (1 run). The labels were bad too, but cleaning them moved one score only from 0.025 to 0.067.

*Check:* generate freely, without feeding the right answer, from an early checkpoint, a late one and the final model. This damage showed only late: one bad run still looked clean at step 1,400 of 1,500. When the environment changes, retrain a recipe that is known to work before you test anything new.

Low loss is not proof either. One run reached a training loss of 0.026 while fewer than 1% of its boxes matched. Held-out loss never improved. It was about 15 times the training loss at the first check and about 45 times at the end.

A few probe items can also mislead. One run looked fixed on 3 to 4 pages and failed the full test: 28 looping pages of 559 against 29 before.

## Layers that never trained

Two traps with vision layers, both silent:

1. **The target list matches no vision layer.** A `target_modules` list with language names (`q_proj`, `v_proj`...) can override the flag that says "train vision layers".
2. **The gradient never arrives.** Parameters were counted correctly, loss looked fine at about 0.13, and the gradient norm was 0.0. The library had failed to attach its gradient hook to this model.

A parameter count catches the first and misses the second. *Check:* count trained modules per part of the model, and test that `lora_B` is not zero after a few steps. `check_adapter.py` does both for a saved adapter.

Nonzero is not the same as large. In one RL run `lora_B` grew by 122%, but the applied change was about 0.04% of the base weights. The run had made 182 optimizer updates where an earlier one made 2,113.

A run that did not train the part you were testing is not evidence that the idea fails. Remove it from the record. One such run, which had probably trained only language layers, was counted as one of two proofs that "vision tuning doesn't help".

## Recipe settings

- **Learning rate gave the largest gain on one strict test.** On a strict format test, the same data gave 85 to 86 correct pages of 199 at 2e-5, and 165 to 166 at 2e-4. The team had called the missing pages a hard core that needs new data. An early test, in which 5e-5 lost to 2e-5 on two sets, had become a written rule. That test ran on shrunk images and older data. True image size and repaired data then gave 191 to 196. Two seeds of that last recipe differed by 5 pages.
- **Read the fine-tuning guide for your model and method, and compare its learning rate with yours.** A gap of ten times is a test to run, not a detail.
- **Write the format as code first.** For that same format, a plain rule on the output of the unchanged model already gave 128 correct pages of 199.
- **LoRA rank:** a rank-32 adapter had a median stable rank below 2 and needed about 12 directions for 90% of its energy. Measure the current adapter before you pay for a higher rank. We never trained the higher rank to confirm.
- **Reading library code is not proof.** An audit read the source and concluded that loss was averaged per micro-batch, so short rows got extra weight. A print in the live run showed the opposite on 48 of 48 calls. Print the value.
- **Masking the prompt from the loss** is normal practice, and it can still have side effects. As a single change it gave more loops on dense reports here (one seed). Test it on every set.
- **Merging two adapters** kept about a fifth of one skill, although the two barely overlapped in weight space. Training them one after the other kept about the same share, so the skills probably conflict however you combine them (one seed each).
- **Throughput:** a real batch of 16 ran faster than 16 accumulation steps of 1, for the same effective batch. How much faster is unknown, because the test was 6 to 20 steps long and finished runs were quicker than its projection. Time a few shapes after warm-up, on your own data.
