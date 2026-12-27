# Measurement: is the number right, and is it more than noise?

> The numbers come from one project, a 4B document-reading model. Use them to see what a fault looks like, not to predict a result. If you cite one, say "in one project".

- [Test the scorer first](#test-the-scorer-first)
- [Measure a model against itself](#measure-a-model-against-itself)
- [Training seeds](#training-seeds)
- [Count documents, not pages](#count-documents-not-pages)
- [Test data in training](#test-data-in-training)
- [Metrics that hide the failure](#metrics-that-hide-the-failure)
- [Same settings on both sides](#same-settings-on-both-sides)
- [When the ruler changes](#when-the-ruler-changes)

## Test the scorer first

Give the scorer answers whose rank you know: the gold, half of each answer, answers moved to the wrong item, empty answers, a file where only some answers are empty or missing, and a file with no rows. `check_scorer.py` does this. Also give your ship/no-ship gate one model that you know is better and one that is broken.

**A gate that rejected the better model.** Five metrics where lower is better had the wrong direction. A made-up candidate that cut an error rate from 0.40 to 0.05 was rejected. Several health metrics gave empty output a perfect score. *Check:* the gate must accept the planted winner and reject the empty model.

**A perfect answer that scored zero.** 707 of 1,503 gold boxes were in the wrong coordinate frame, so the gold itself scored 0.0000 on the affected metric. *Check:* score the gold against itself through the full pipeline.

**The limit of that check.** In another set, every box had x and y swapped, and gold against gold still scored 1.0. An error on both sides cancels out. *Check:* draw the labels on the input and look.

**Checks that passed on nothing.** A test for "all rows are fine" passes when there are no rows. A probe read the wrong response field, scored 52 empty strings out of 52, and reported zero failures. *Check:* print how many items were checked and fail at zero. Fail if the server generated tokens but your parsed text is empty.

## Measure a model against itself

Temperature 0 does not promise the same output twice. Batching, kernels and speculative decoding can all change it.

- On 96 dense pages, only 10 were byte-identical between two runs of the same model and prompt. Later, a deterministic server setup gave identical output on every repeat.
- In that same test, one metric of several (65 scoreable pages) called the prompt better than itself: +0.0289, 95% interval [+0.0006, +0.0623]. A 95% interval does this about one time in twenty.
- Seven regressions from single runs were read again with three runs. Four got worse, one held, one mostly vanished and one changed sign. In the production serving mode, that last one was a loss again. Repeat runs in the mode you ship.
- Counts of rare failures move a lot. The same weights looped on 16 and then 11 of 731 pages.

*Do this:* run each side three times or more. Average per item, then compare per item. A difference that repeat runs of one model can produce is not a result. A bootstrap over items alone can't see this, because it assumes each item's score is fixed. The spread that you see is a lower bound: a retrain adds more.

With many metrics, some intervals will exclude zero by chance. Pick the main metric before the run and correct the rest for the number of comparisons.

## Training seeds

Same data, same settings, two training seeds, three test runs each, checkbox F1 on 21 pages:

| Seed | Run 1 | Run 2 | Run 3 |
|---|---|---|---|
| A | 0.7055 | 0.7679 | 0.7093 |
| B | 0.7912 | 0.8568 | 0.8361 |

The means differ by 0.10, mostly because of two pages. Another pair of seeds differed by 0.04 on 23 pages. Earlier, single-run drops of 0.020 and 0.027 on this kind of test had been enough to reject two checkpoints.

Perfectly repeatable tests say nothing about a retrain. On a 199-page test, one seed scored 196 three times and the other scored 191 three times.

*Do this:* before a data or recipe comparison, retrain the baseline once with a new seed. The gap is one estimate, not a spread, so the real noise can be smaller or larger. Pin the base model revision first, or the "seed only" change includes upstream changes.

## Count documents, not pages

A 731-page test had only 21 pages with a usable checkbox score, from 7 documents. With the noise seen between real models, its chance of confirming a true gain of 0.03 was about 7%. Three weeks of decisions used it before anyone calculated this, although early notes had warned that it was too small.

*Do this:* print the number of scoreable items and independent documents next to every score. Pages of one document fail together, so resample documents. With 5 documents or fewer, a two-sided sign-flip test can't reach p = 0.05, whatever the gain.

A tie from a test this small means "can't tell". It does not mean "no harm".

## Test data in training

**Training data was also used as test data, more than once.** In one case the item ids were literally in the training files, and nobody had compared them. In another, both sides held items out by a hash of the id, but wrote the ids differently. So each side held out different items. In a later test set, comparing source documents caught 24 candidate pages that a check by page id would have let through.

*Do this:*

- Compare source documents, not rows. Two pages of one report are not independent.
- Compare content as well as ids. `check_overlap.py` does both and names items it couldn't check. It matches only identical image files, so add a perceptual hash if pages were rescanned or resized. Hash each page at four rotations if some were turned. Crops can still slip through.
- Hide one known copy in the training set and prove that the check finds it.
- Check the loss-curve "validation" set too. Here it had been cut from the training rows, so it could never show overfitting.

Overlap does not tell you how much the score was inflated. Measure that on clean pages, or say it is unknown.

## Metrics that hide the failure

**The metric skipped the failing case.** Blank pages had an empty correct answer. The model drew one page-sized image box on most of them, and the metric for invented text didn't count image boxes. Read raw failures before you choose a metric.

**Text score up, format gone.** On 350 pages the text F1 was 0.846. Of the 199 pages that needed a line-number table, none met the exact format. Score the required shape separately.

**Text up, layout broken.** A model cut paragraphs into single lines. Text scores improved on the same pages, while box recall fell by 0.196. Pair each text metric with a layout metric.

**Structure score down, reading unchanged.** A metric that checks the total of each group fell by 0.457 because the model put the same content into fewer blocks (10.8 per page, down from 25.4). Numbers were read just as well (0.687 against 0.678). Pair each structure metric with one that ignores grouping.

**A probe that beat nothing.** On 112 checkboxes the model had got wrong, a forced-choice test picked the right state 88.4% of the time. Of all 128 failures, 115 were unchecked boxes, so always answering "unchecked" would have scored 89.8%. Print the score of the constant answer next to every probe.

**A tie that hid extra content.** A new model tied with the old one in the main score. On multilingual pages, 41% of its blocks matched nothing in the answer key. The older model had 30% on the same key, in a separate run. Report invented content as its own number, for each group of inputs.

**One document that owned the metric.** Of 78 pages scored for checkboxes, 57 came from one document family. More than 99% of its checkbox labels were wrong, because status icons had been labelled as checkboxes. At least five models were judged on it.

## Same settings on both sides

Two models looked worse than the current one only because their output limit was 3,072 tokens and its limit was 8,192. Long pages were cut.

*Do this:* store a fingerprint with every score: weights, prompt hash, input size, output limit, decoding settings, answer-key hash, scorer version. Let the comparison script refuse when any field differs, except the one you test. Take the values from the request that was sent, not from the config.

## When the ruler changes

- Never subtract two scores from different reports. The same weights scored 0.742 and 0.651 on one test nine days apart, and the cause was never isolated.
- When you repair gold labels, score every model again. Saved raw outputs make this free. Keep them.
- Corrected gold can turn the story around. In one document family, 1,188 of 1,193 "checkbox" labels were wrong, almost all of them screen icons. Before you chase a gap, find out which documents own most of the metric.
- Try each defensible scoring rule on the same saved outputs. One score moved from 0.613 to 0.721 only by changing how a mark was tied to its label (21 pages).
- Record the baseline by weights, prompt, serving setup and gold version. One candidate's win over "the current best" was in fact measured against an older model.
