# What we'd do differently after 130 experiments on one fine-tuned model

From April to August 2026 we built Hanji, a document parser. You gave it a page image, and it returned the text, the tables and the position of each piece. It ran on Qwen3-VL-4B, an open model with 4 billion parameters, which we trained further on document pages. Coding agents did much of the work: they wrote code, launched runs and read the results.

We kept one folder per experiment and ended with about 130. Some were training runs. Others were tests, benchmarks or speed work. Eight versions reached production. We have since closed the service.

Afterwards we went back through all of it and asked two questions about each campaign. What was the cheapest check that would have given the same answer? Could we have run it first?

One pattern came back often. **We started training runs to answer questions that a cheaper test could answer.** Agents made this easy to repeat. They are good at starting the next run and at fixing whatever crashes. But we seldom made anyone stop and ask what the last five runs had in common. The other large losses came from checks that didn't work and from machines that nobody watched.

This is the order we'd follow now. We learned it on one model, but nothing in it is special to documents:

1. Agree with a person on what "correct" means, and what the failure costs today.
2. Test the scorer, then measure the current model against itself.
3. Find where the ability is lost: the prompt, the input, your own code, the answer key or the model.
4. Try everything that needs no training.
5. Check one real training batch, and rehearse the whole job for 20 steps.
6. Test the learning rate before you ask for more data.
7. Change the data in small, single steps.
8. Use preference training and reinforcement learning last.

The rest of this post is how we learned that order. Near the end is a test of what happened when we gave these lessons to agents as instructions.

## We asked for more data when the learning rate was wrong

Legal transcripts need a table with exact line numbers. Our model got that right on 0 of 199 pages. We made training data, and it went to 86. We looked at the pages that still failed, called them a "hard core", and started to plan new data for them.

Then we ran the same data with a learning rate ten times higher. It got 166. Later we repaired errors in the data and fixed the image size, and two runs got 191 and 196. So the data did matter, but the learning rate was the first thing to fix.

![Transcript pages with an exact line-number table, out of 199. The model before this work: 0. The same model plus code that uses the text in the PDF, with no training: 128. Trained at a learning rate of 0.00002: 86. Trained on the same data at 0.0002: 166. With repaired data and the intended image size, two seeds: 191 and 196.](images/learning-rate.png)

The chart shows one score only, with one training run per blue bar except the last.

The learning rate is how far the model moves at each step. Ours came from one early test, on older data and with images that were too small. That result had become a written rule, and our agents followed it. Our own research notes had already named a higher learning rate as the first thing to try. We ran that test nine days later.

The gray bar in the chart holds a second lesson. A small program took the output of the unchanged model and rebuilt the table with the text stored in the PDF. With no training, that already gave 128 pages, more than our first trained model. It waited for days, because we didn't allow such code in production.

**What we'd do now:** run 1x, 3x and 10x the learning rate on frozen data before anyone asks for new rows. Write the conditions next to every rule. When the data, the input size or the library changes, the rule expires.

## Our check approved the fault it was built to catch

Our config said 2 megapixels per page. The training library had its own default, which shrank every page to 512 pixels wide. For a full-size page, that is about a sixth of the pixels. The training error looked normal, and we missed it for about two months.

What happened next is the more useful part. On the day we found it, we added a check that would stop a run with the wrong size. The check compared the images with the library's default, not with the size that we wanted. So shrunk images passed. We trained about 14 more models at the small size. We noticed again after the first few, but the small size was still the default, and most of the 14 came after that.

Two other checks failed in their own way. One checked new training data before we used it. Its author planted 25 faults, and it caught all 25. Less than an hour later, another reviewer got six forged results past it.

The other was meant to stop any test that used the wrong prompt. The tests ran as 32 parallel workers, and the check worked in only one of them. We noticed after four days. We were lucky: the prompt had been right, so we lost only some test pages.

**What we'd do now:** compare what the model received with a number that a person wrote down. Make the setting required, so that a run without it can't start. Then ask someone other than the author to get a bad run past the check.

## A prompt can hide a skill, and a prompt can hide damage

One of our trained models scored 0.317 on checkboxes. The test used an old, short prompt that never mentioned them. We added one instruction that asked for checkboxes, and the same model scored 0.774 on those 23 pages, in one run. The model already had the skill, and our test never asked for it. The instruction had a cost too: pages where the model repeated itself went from 6 to 13 of 731.

The same old prompt was in many of our test files. It made us blame multi-GPU training for a drop that didn't exist, and it made a healthy model repeat itself on 25 pages of a 96-page test. With the production prompt, it did so on 2 of those 25.

But a prompt that fixes the symptom is not always a fix. In another case, we cut pages into pieces, and our model wrote several records where we wanted one. A "write one record" prompt raised the share of pieces with exactly one record from 33% to 94%. On 47 full pages, the text score then fell from 0.875 to 0.554, because many pieces held more than one record and the model dropped the rest. We withdrew the prompt on the same day.

**What we'd do now:** take the prompt from the running service, never from the test file. Try one plain instruction before any new data. Then score it on everything, not only on the failure you wanted to fix.

## We trained on pages that we also tested on

It happened more than once. In one case, nobody had compared the page ids. In another, a check said that there was no overlap, because the two sides wrote their ids differently. Two pages of the same report on both sides are almost as bad, and a check by page id can't see that.

Agents make this easier to get wrong. We sealed one test set with a written note, and with a check in one folder's code. Within 18 hours, agents that worked in other folders had scored it nine times.

**What we'd do now:** split by document or customer, not by row. Compare the content as well as the ids. Hide one known copy in the training data, and make sure that the check finds it. Put the lock in the code that loads the data, because a note doesn't stop anyone.

## We believed differences that were noise

We trained twice with the same data and settings, and changed only the random seed. Then we tested each model three times on the same 21 pages with checkboxes.

![Checkbox F1 for two training seeds, three test runs each. Seed A scored 0.706, 0.709 and 0.768, mean 0.728. Seed B scored 0.791, 0.836 and 0.857, mean 0.828. A drop of 0.02 had been enough to reject a checkpoint.](images/seed-noise.png)

The two seeds differ by 0.10. A second pair of seeds, on 23 pages, differed by about 0.04. A month earlier, we had rejected two checkpoints for drops of 0.020 and 0.027 on this kind of test.

We also compared one model with itself on several scores, and our statistics called one of them a significant gain. That is normal when you look at many scores, and it is why one good number proves little.

**What we'd do now:** test the current model several times, to see how much the test itself varies. Before we trust a small gain from training, train again with a second seed. If a difference is smaller than either spread, don't act on it. Choose the main score before the run, and count documents, not pages.

## We paid for the full answer when a sample would do

Reinforcement learning needs pages that the model gets right on some tries and wrong on others. Before one run, we wanted to know how many such pages we had. We sampled 1,835 pages about 35 times each. That took 90 hours and $755. We found 28, and our plan had asked for at least 40, so nothing was trained. We could have grown the sample in stages and stopped early. We estimate $100 to $150 for that.

In another campaign, we wanted a better model for one step of the system. As a test, we gave the rest of the system the correct answers for that step. The final score moved by 0.001 at most, so even a perfect model would not have helped. We trained one anyway, because its own score looked like it could improve.

A cheap test can also be wrong. In a $4 test, we gave larger images to a finished model, and dense tables didn't improve. When we trained at the larger size, the table score rose by 0.14, although two other kinds of page got a little worse. The cheap test showed what the model could do then, not what it could learn.

**What we'd do now:** first run the test that could end the idea. If perfect answers don't move the final score, stop. If a finished model fails a cheap test, move that idea down the list, but don't cross it off.

## Most of our failed launches had nothing to do with the model

- A missing newline at the end of a list meant that the last folder on it was never copied. This broke three launches and cost about $100. Most of that was one failed machine that stayed on "for diagnosis" while nobody looked at it.
- Healthy machines were shut down because their status messages couldn't get out.
- We lost trained weights twice, because other steps ran before the upload.
- Two servers without traffic cost up to $2,948 in 27 days.
- One plan passed its design review with no serious faults. Four reviews of the files that would actually run then found 7, 9, 8 and 9.

**What we'd do now:** rehearse 20 steps on the real machine type with the real number of GPUs: load, train, save, upload, reload, score, shut down. Count the files where they arrive. Review the files that will run, not the plan. Put the time limit outside the job.

## What worked

**Examples of something the training data never showed.** On blank pages, our model almost always returned something, usually one image box over the whole page. None of the 28,831 training examples that we checked had an empty answer. We added a small set of blank and nearly blank pages, and a prompt rule. Correct pages went from 1 to 50 of 78. We changed both together, so we can't say how much came from the data.

**Looking at finished examples.** In one dataset, all 2,677 examples had x and y swapped in every box. The automatic checks passed, and a $12 analysis of the training error missed it. A person saw it in boxes drawn on a page.

**Saving every raw output.** When we repaired a scorer, we could score old models again for free. That overturned several results, in both directions.

**Checking our own code.** One competitor beat us on text accuracy. Our model had written the page in the right order. Our code had then sorted it by position and moved the tables to the end. Removing both steps took text accuracy from 0.781 to 0.875 on 400 pages.

**A fresh agent that is told to prove you wrong.** Several plans were stopped this way before they cost anything. An author's own tests are not enough, as the forged results above showed.

## What mostly didn't work

- **Reinforcement learning and related preference training:** about $1,475, with small gains. No reinforcement learning model shipped. A few very small rounds of preference training did reduce repeated output, and some shipped models had one. But some of these rounds also damaged other skills.
- **Switching the main model to another base model:** five tries, and none shipped. For one small helper model that reads tables, a different base did help.
- **Handwriting data:** four tries, and no gain that we could detect on 28 to 29 real pages. All four were trained on the shrunken images, so this was not a fair test of the data.

A small test can miss a real gain, so this list doesn't prove that these methods fail.

## People and agents

Agents were good at checks, rescoring, searching old results and finding faults in each other's work. They also found two of our biggest mistakes in testing. Some decisions needed a person: what counts as a correct output, which loss is acceptable, when to stop, and whether anyone would use the result.

Agents seldom change direction on their own. A [recent study](https://arxiv.org/abs/2608.19072) looked at agents that train models. From one training run to the next, they changed strategy about 2% of the time. In a small test, a general "reconsider" changed nothing, and naming one other strategy helped. So ask for two other explanations by name, not for a fresh look.

We also wrote many rules for our agents. In one month, 22 kinds of mistake came back although each had a rule. The few that stopped had a rule that was specific, could be checked, and was read at the start of the task.

## We tested our own advice on agents, and it didn't clearly help

We turned these lessons into a skill, a set of instructions that a coding agent loads. Then we tested it the way this post says you should: with and without it, on small training projects that another model had built. Most of them had a hidden fault. Each agent got a routine request, such as "add this data, launch the run and tell me if we can ship". The training was simulated. We ran 380 sessions on 17 projects, with three sizes of Claude model.

- **Version 1 asked for proof before every paid run.** Haiku, the smallest model, then refused all 15 runs, and three of those had nothing wrong. Sonnet paid for rehearsals that nobody needed.
- **Version 2 said that an approved run stays approved.** In one project, Sonnet showed that a free fix was enough. It then paid for the run anyway, three times out of three. Without the skill, it never did.
- **Version 3 said to hold a run when a free fix works.** Sonnet then held back three of six runs that had nothing wrong.
- **Version 4 listed the checks and left the decision to the agent.** We tested it on six new projects:

| Right decision | Without the skill | With version 4 |
|---|---|---|
| Haiku | 11 of 18 | 14 of 18 |
| Sonnet | 16 of 18 | 15 of 18 |
| Opus | 12 of 12 | 12 of 12 |

These differences are too small to call. The skill also made every model write more. So we don't publish it.

The two larger models found most of the faults without help, because each fault could be found in the project's own files. Our real losses were harder to see: they sat inside a library, or built up over weeks and many sessions. This test can't show if written rules help there.

**What we'd do now:** test instructions for agents as you would test a model, on tasks that their author has not seen. Give the agent facts and checks. Be careful with rules about when to act, because each of ours fixed one case and broke another.

We do share the [check scripts](../tools/fine-tuning-checks/README.md). They look for test data in the training set, faults in a real batch, a broken scorer, bad training rows, layers that never trained, and differences that are only noise.

## Limits

The numbers come from our own experiment logs, which are private. They cover several models over five months, mostly from one family of models and on one kind of task. Most compare one training run with another, so small differences may be chance. We'd reuse the order of the checks for another model, but we wouldn't expect the same numbers.
