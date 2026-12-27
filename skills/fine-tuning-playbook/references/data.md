# Data: labels, synthetic pages and dose

> The numbers come from one project, a 4B document-reading model. Use them to see what a fault looks like, not to predict a result. If you cite one, say "in one project".

- [Look at the final rows](#look-at-the-final-rows)
- [Label faults that pass every check](#label-faults-that-pass-every-check)
- [Answers that never appear](#answers-that-never-appear)
- [What a new lane teaches by accident](#what-a-new-lane-teaches-by-accident)
- [Synthetic data](#synthetic-data)
- [Finding bad labels](#finding-bad-labels)
- [Dose](#dose)

A "lane" here is one source or type of training rows, such as "synthetic checkbox pages".

## Look at the final rows

Check the packed file that the trainer reads. One self-check reported 669 of 669 while 89 pages had lost 783 rows, because it compared an early stage with itself. A quality filter had removed readable rows from the answers. The page still showed them, so the model would have learned to skip text. A person had reviewed 11 of those pages before anyone knew. Comparing row counts with the final answers found it. In another lane, 62% of the pages had a blank header row in the answer. A person caught that one before training.

*Rule:* a quality filter may reject a page, and its log must say which kinds it rejects. In one test of 120 synthetic pages, 37 of 40 tables at the bottom of the page were dropped, 30 of them through a reading-order bug. It must not edit the answer.

`check_targets.py` covers types, prompts, JSON, boxes, empty answers, long runs, length and broken characters. Then open 20 rows and compare them with the input by eye.

## Label faults that pass every check

**Swapped axes.** In one lane, 2,677 of 2,677 rows had x and y swapped in every box. All values were in range and the JSON was valid. A second pipeline made the same mistake on 14,466 of 14,466 boxes, and there gold against gold still scored 1.0. *Check:* text boxes are usually wider than tall. On clean lanes the median page had at most 18% tall boxes. On the swapped lane it had 80%. Judge each lane alone, because a small bad lane hides in the median of the file.

**Wrong type.** 4,346 of 4,346 rows held a list where the trainer expected a JSON string. No error was raised.

**Wrong prompt.** 1,087 rows carried the labelling model's prompt instead of the production prompt.

**Wrong image.** A join on bare file names would have attached the wrong image to 500 rows, and the check for missing images would have found none missing. It was caught before launch.

**Repaired, but not everywhere.** A lane with bad boxes had been diagnosed weeks earlier. The fix never reached the copy that trained.

**Poisoned endings.** One label held 106,919 characters of a repeated mark, and some pages were cut before the stop token. The model then scored a text F1 of 0.019 and looped on 83% of outputs, while its eval loss looked healthy at about 0.23. After a clean-up that fixed several faults together, the same settings scored 0.957, and 10% of outputs still looped.

## Answers that never appear

On blank pages the base model gave the correct empty answer on 25 of 80. After fine-tuning it was about 1 of 80. None of the 28,831 training rows that were checked had an empty answer, because the pipeline had dropped every empty page. That is the likely cause, not a proven one.

Sixty blank pages, 120 nearly blank pages and a prompt rule took the next model from 1 to 50 correct pages of 78. The tests of the rule alone conflict. With no training, a rule at the top of the old prompt gave the old model 63 of 78. The full new prompt, with such a rule at the top, left it at 1 of 78.

A later model reached 76 of 78. Of those test pages, 48 were synthetic and 29 came from one document. On 34 real pages from another source, the same model scored only 0.26.

It also cost something elsewhere. That same model had three times the share of near-empty rows, and it stopped early on 64 of 426 multilingual pages.

*Check:* list the answers that should be possible: empty, very long, "not present", refusal. Count each one in the training file. Zero is a finding. Then test on pages from a source you didn't train on.

## What a new lane teaches by accident

- **What its pages leave out.** A lane of dense lists without table headers was followed by corrupted table headers on 14 of 24 ledger pages, against 3 or 4 without the lane. The same lane plus 36 rows with table headers caused none. One seed each.
- **Its format.** About 12% of rows used one block per line, against the prompt. The model then switched format page by page. Relabelling about 8% of rows cut that from 12 to 7 of 96 pages.
- **Its runs.** One synthetic template had runs of up to 167 blank cells. The longest run in 4,072 real pages was 25. After a repair the model still looped, so this was not the whole cause.
- **Its negatives.** After 32 "don't do this" examples were added without matching "do this" ones, 15 of 199 real pages lost the wanted output in all three test runs, and 9 others gained it. Another small lane and the training prompts changed too, with one seed, so the cause is not proven. The page text stayed readable, and a text metric would have missed it.

*Do this:* for every lane, write what it shows, what it leaves out and what it could teach by accident. Test the skills that are *not* in the lane.

## Synthetic data

- **Compare it with real data by measurement, not by label.** In one generator, only 25% of synthetic pages labelled "heavy damage" measured as heavy against real scans. The measure also reacted to layout and resolution, so score an undamaged control too.
- **Make sure a person could read it.** A filter that measured surviving ink passed 19 pages where OCR recovered only 58% of the numbers, against 87% on clean pages.
- **A score on your own validation pool says little about other pages.** Over 15 checkpoints of one run, the synthetic validation score had no correlation (-0.02) with the score on 150 real tables. In another set, 1,968 tables came from only 7 document families. The model scored 0.579 on those and 0.424 on unseen documents, the same as before training. Test on real pages from a source that gave you no training rows.
- **New content looked better than repeated content** in one matched pair. About 26,000 new synthetic blocks gave small, clear gains over the baseline on 4 of 6 tests. Repeating the same amount of old rows tied on all 6, but was ahead of the new rows on one. One seed each.
- **Pattern before dose.** Correcting the line style of synthetic tables moved a detector from 0.61 to 0.67 at the same dose, on 24 target tables. Raising the dose with the correct lines gave 0.655. One run each, and the score on all 591 tables fell from 0.72 to 0.70.
- **Some gaps did not close.** Four runs with three kinds of handwriting data, one of them real pages, gave no detectable gain on 28 to 29 real pages. Many of the lost points in the first run came from how text was grouped, not from misread ink.

## Finding bad labels

- **High loss found some faults here and missed others.** With planted faults, the worst 10% by loss held 35% of corrupted texts, but only 6% of rows with missing content. Chance is 10%. Plant faults in your own data before you rely on it.
- **"Not flagged" is not "clean".** At least 29 of 64 unflagged control pages were judged suspect in a blind review. Add controls and planted faults to every audit.
- **A flag is a question.** One detector was wrong on 66 of 66 flags. The earlier plan to drop those rows would have thrown away good ones.
- **Agreement can be shared error.** Two readers from the same model family are one witness.
- **Check the judge by class.** An automatic reader that wrote only lower case passed 44% of ordinary phrases and 1.5% of names. Ignoring case on the saved scores raised the names that passed from 115 to 2,686 of 7,864, with nothing generated again.
- **Hard negatives can be missed positives.** If you pick negatives by a feature of the positive class, you also collect the positives that the labellers missed. Read a sample first.
- **Cleaning helps, within limits.** People looked at 2,262 real tables and removed 175 with bad boxes. The same recipe then gained 0.021 on table structure, and much less on two other metrics, in one run.
- **Labels repaired only where the model disagreed** push its score up. Repair blind, and score every rival again.

## Dose

- Measure dose in tokens or characters as well as rows. One lane was 1.4% of rows and 9.1% of the supervised characters.
- Recompute it from the file that trains. Stored counts were about 6% too high in three lanes.
- A lane that was recorded as unchanged had 0 of 369 identical answers, and another lane had grown to five times its share. Compare the old and new files by content before training.
- Patching a finished model: 77% new data broke an old skill at the first checkpoint. About 35% new data passed the checks for checkboxes, blank pages and loops at all five checkpoints, with no proven gain on the target. Both runs replayed old lanes. One run each, and more than the dose differed.
