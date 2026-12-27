# Loops, DPO and GRPO

> The numbers come from one project, a 4B document-reading model. Use them to see what a fault looks like, not to predict a result. If you cite one, say "in one project".

- [Check the detector](#check-the-detector)
- [Is the loop real, and does it matter?](#is-the-loop-real-and-does-it-matter)
- [What caused loops here, and what didn't](#what-caused-loops-here-and-what-didnt)
- [Stopping loops while serving](#stopping-loops-while-serving)
- [DPO](#dpo)
- [GRPO: tests to run before you pay](#grpo-tests-to-run-before-you-pay)

A loop is output that repeats until the token limit. The score is not the only cost: a loop also uses the full token limit and makes that request slow.

## Check the detector

**Symptom.** 4.84% of decoded pages went to a paid fallback. In one two-week window, 41 to 46% of those carried the "repetition" label.
**Wrong explanation.** The model loops too much. Train it out.
**Cause.** The detector. On 70,156 pages that had finished correctly it fired 2,110 times. In the production sample we could inspect, 243 of 255 fires of one rule were dotted leader lines, as in a table of contents. On 3,847 pages that hit the token limit it caught 852, or 22%. A simpler check for the limit was already catching all of those.

*Check:* run the detector on known-good and known-bad output before you train on it, bill by it or count wins with it. Split the count by rule. Measure on the raw output: a parser that dropped the cut-off end made a run of 3,115 cells read as 12.

A second detector had a similar fault. DPO pairs were picked with rules from both. In 8 of 32 pairs, the "bad" answer was not broken.

Set thresholds on one set of clean pages and report false alarms on another. Our replacement had 0 false alarms on the pages used to tune it, which proves little by itself.

## Is the loop real, and does it matter?

- **Prompt first.** Of 25 pages that looped in a test, 2 still looped with the production prompt.
- **Then the serving request.** A 7-character image tag, added at serving time, let the same weights answer most looping pages of one kind. Several training runs had not cleanly fixed them.
- **Repeat.** Of 11 pages that hit the limit in one run, only 5, 6 and 7 did so in three more runs of the same weights.
- **Count it in production.** Here it was at least 0.30% of production decodes over three days, and no request flagged as a loop failed. An $808 RL campaign had been aimed at it. Count real loops and flagged requests apart: most of the requests with the "repetition" label came from the faulty detector.

## What caused loops here, and what didn't

| Explanation | Result |
|---|---|
| Training rows were cut, so the model never saw an ending | Not the cause here. 0 of 13,340 rows were over the limit at the small image size we trained on. At the real size 72 were, so check yours |
| Long pages loop | Length predicted loops only until pages were compared within one document |
| Bad rows with long blank runs | Repaired, no cure. Loops went from 9 to 6 of 135 pages on one set, but from 21 to 26 pages over all 15 sets. Production had 2 and 6 |
| Add data that shows how to stop | Mixed. Together with rotated pages, looping pages went from 9 to 14 and 18, in two seeds, and the two additions were never tested apart. Earlier, extra dense tables were followed by a fall from 11 to 3, in a single run |
| Lower learning rate | Worse in the later recipe: 9.3 of 96 dense pages hit the limit at 2e-5, 4.7 at 2e-4 (one training run each) |

Changing the data usually changed *which* pages looped. Once a loop had started, the model's own output kept it going. In 12 of 12 saved loops the next repeat was almost certain. On 5 pages tested, none would leave the loop after its own text, but 3 would after another model's clean text. Clean training rows don't contain that state.

Run the untrained base model on the looping items. If it finishes them, training probably added that trigger. The tendency can still come from the base model.

A model that writes more can reach the limit on pages it used to finish. Budget the limit with output length.

## Stopping loops while serving

- **Take the no-repeat window from your data.** The longest legitimate repeat was 988 tokens. A window of 16 would have forbidden part of 61% of the correct answers, and 40 would have forbidden part of 12%.
- **Prove that the ban is applied.** In SGLang 0.5.12 with n-gram speculative decoding, 8 guarded requests in a batch put all 8 bans on the first request.
- **Put it on the retry path** if it forces speculation off. Here that raised median latency from 2.63 to 6.75 seconds.
- **Don't retry the same request on a deterministic server.** It returns the same loop.
- **Compare the fallback with what it replaces.** One fallback returned an empty page in place of 75 good blocks.

## DPO

What seemed to work: 15 to 32 pairs from the same model on the same page, with its own loop as "rejected" and its clean answer to a slightly different prompt as "chosen". Looping pages fell sharply on more than one model. The test was not fully separate from the pairs, so the size of the gain is not reliable and we don't quote it. In a later run, only the version after 1.2 passes was accepted, and those after 2.4 and 8 passes were rejected, so save early checkpoints. *Check:* take pairs from pages that no test uses.

Treat it as one small try with a stop rule. It also failed once, and it damaged other skills. One run lost 0.114 on checkboxes and 0.029 on multilingual pages, with no pairs from either. Another lost 0.081 on multilingual pages although it had a multilingual pair.

What went wrong afterwards:

- It did nothing for a later model: +1, -1 and -3 looping pages over 1,025 pages, in three readings of one trained model.
- Pairs ran out. On another model, 87 of 115 looping pages gave no clean sample at temperature 0.7 or 1.0.
- One run used the gold text as "chosen", with no blank page in its 112 pairs. Training metrics were perfect. The model then invented 84.5 words per nearly blank page on average, against 2.6. Put blank pages in the pairs.
- When a plan stops because it has too few pairs, say what may replace it. Twice, the replacement used gold text as the good answer. The first time it failed badly. The second time, two of three methods failed the test on nearly blank pages, and no model shipped.
- Three stopping points of one run gave three different verdicts. Fix the step before the run.

## GRPO: tests to run before you pay

About $1,475 of GPU time on RL and preference tuning produced small, narrow gains. No RL model shipped. One model with a small DPO step did. $755 of it went on one full run of test 4, which trained nothing. Run these tests on a small sample first, and grow the sample in stages (about 100 items, then 300 to 400). Stop when even a hopeful reading falls below your bar. Our estimate is that stages would have cost $100 to $150.

1. **Attack the reward.** One box as big as the page scored 1.000. A wrong competing value kept a perfect score on 150 of 150 pages. A reward that doesn't react may be blind.
2. **Plant a loop.** A 32-cell loop cost 5% of the reward, while leaving out a quarter of the page cost 33%. The reward preferred the loop.
3. **Compare its ranking with the ship metric** on saved samples. One reward gave 0.056 to an answer with 98% of the content and 0.744 to another with the same kind of fault.
4. **Count items that sometimes fail.** Of 1,835 pages, only 28 were clearly flagged as loops in 20 to 80% of samples, 318 were unclear, and 82% were never flagged. The detector was later found faulty, so check it first. Items that always or never fail teach nothing. Repeat the count: in another campaign, two rounds of 8 samples found 40 and 37 such pages, with only 30 in common.
5. **Check sensitivity.** One wrong cell in a 90-row table moved a page-level reward by 0.0007.
6. **Look at the training mask.** A trainer setting such as TRL's `mask_truncated_completions` removes cut-off samples from the loss, and those are the loops you wanted to punish.
7. **Put pages where the right answer is empty in the reward test.** Then check that the size of each penalty is large enough to matter, not only that its direction is right.
8. **Count optimizer updates** and the size of the applied change, not tokens per second.
