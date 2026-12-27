# Where runs and money were lost

> The numbers come from one project, a 4B document-reading model. Use them to see what a fault looks like, not to predict a result. If you cite one, say "in one project".

Read this before you plan a series of runs. Each row is a mistake that was made, what it cost, and the check that would have shown it first.

- [Wrong question](#wrong-question)
- [Wrong diagnosis](#wrong-diagnosis)
- [Broken launches](#broken-launches)
- [Checks that approved the fault](#checks-that-approved-the-fault)
- [Money that nobody watched](#money-that-nobody-watched)
- [What worked, and is worth copying](#what-worked-and-is-worth-copying)

## Wrong question

| What was done | What it cost | Do this first |
|---|---|---|
| A full survey looked for pages that an RL run could learn from. It found 28, and the plan needed 40 | $754.70 and 90 hours, with nothing trained | Survey in stages: about 100 pages, then 300 to 400. Stop when even a hopeful reading misses the bar. Estimated cost: $100 to $150 |
| A model was trained for a stage where a perfect answer added at most 0.001 to the final score | One training campaign | Put the correct answer in place of that stage and score the whole system |
| Three experiments tried to add a skill that a colleague's model already had. None did better | Two trainings and one merge | Search old results and other people's models |
| Several training runs did not cleanly remove one kind of loop. A 7-character tag in the serving request removed most of it, and more runs were trained after the team knew that | Several runs | Try every free change to the request first |
| Routing for a second deployment was built, merged and removed on the same day. The owner never wanted it | $10.72 and a day | Ask "if this works, will you run it?" |
| A speed plan had 11 review rounds before its first load test, which it failed | About $36 and much review time | Test the claim that can end the plan first |

## Wrong diagnosis

| What was done | What it cost | Do this first |
|---|---|---|
| The learning rate was fixed at 2e-5 by a written rule. The remaining failures were called a hard core that needs new data. At 2e-4, the same data took correct pages from about 86 to about 165 of 199 | The test ran nine days after their own research had ranked it first. Work on a new data method had already started | Test 1x, 3x and 10x on frozen data |
| The rule itself came from a test on shrunk images with older data | Two months of runs that followed it | Write the conditions next to every rule, and test again when they change |
| Seven models were rejected for a fault. The test had sent them an old prompt | One needless retrain. Four models were scored again, and three were declared void | Compare prompt hashes before scoring |
| One untested theory, "multi-GPU training breaks the model", came from the same wrong prompt | A twin run was planned to test it | Repeat the comparison with equal prompts |
| A $4.10 probe on the finished model said that larger input can't fix dense tables. Training at the larger size then gave +0.142 on tables, with small losses on nearly blank and degraded pages | A wrong route | Use a probe to order work, not to close a training option |
| An eval ran in full after its own stop rule had fired. It confirmed the stop | One full eval | Treat a fired stop as the answer |

## Broken launches

| What happened | What it cost | Do this first |
|---|---|---|
| A list had no newline after its last line, so the last folder was never copied. Three launches | About $100. Of that, $77.53 was a failed machine kept "for diagnosis" while nobody looked | Compare the file count with the launcher's own list, on the receiving machine |
| Healthy machines were stopped because their status channel had no login | About $33 | Test the channel in the rehearsal. Look at the machine before you stop it |
| Trained weights were lost because other steps ran before the upload, twice | $47 to train the first model again. About $64 for the second | Upload each checkpoint during training, and check the remote copy before shutdown |
| A setting that worked on 2 GPUs froze on 8 | A failed launch | Rehearse at the real number of GPUs, also for a "config only" change |
| Four review rounds of the launch files found 7, 9, 8 and 9 serious faults, after the design had passed with none | Review time | Review the exact files that will run |

## Checks that approved the fault

The most useful group, because each team had already done the right thing on paper.

- **It compared with the default.** A library shrank almost every page to 512 pixels wide. After the discovery, a check was added on the same day. It compared the batch with the library's silent default, so shrunk batches passed. About 14 more runs trained at the small size. Most of them ran after people had noticed again, because the small size was still the default. *Do this:* compare with the value a person wrote down, and make the setting required.
- **Its author tested it.** A gate caught 25 of 25 faults that its author had planted. In less than an hour, an outside reviewer got six forgeries accepted. *Do this:* ask someone else to beat it.
- **It worked only for one worker.** A prompt check was built to stop on error. For 31 of 32 parallel workers it did nothing, for four days. *Do this:* test it at the real worker count.
- **It wasn't there.** The check was on the main branch. An older branch without it wrote three empty results a week later. *Do this:* put the check in the shared service, or bring it to every active branch.
- **It was too strict.** A healthy 20-step run was stopped because a check expected good output at step 20. A wrong path in the same check stopped another. *Do this:* prove that a known good run passes.

## Money that nobody watched

- Two endpoints without traffic cost up to $2,948 in 27 days, about a fifth of that month's serving bill. A guard did report one of them, on line 73 of 74, under about 70 false alarms.
- One of the two still had a customer route on it. Find the owner before you remove a server.
- Benchmarks through a paid API cost $1,285 in a month. Credits hid it, so nobody saw a bill. *Do this:* print items times price before a launch, and cache every paid answer by input and settings.
- A 52-minute training used a machine that was rented for 8.6 hours. *Do this:* shut down on the "finished" marker, and record the cost of each phase.
- For most of the models that shipped, nobody had recorded the training cost. *Do this:* write one cost line per run, wins included.

## What worked, and is worth copying

- **Rescore instead of retrain.** Saved raw outputs answered many questions at no cost. A handwriting "gain" of 0.087 became a tie when the same files were scored without regard to text grouping.
- **Write the scientific stop rule first.** One later campaign wrote its entry rule before measuring, missed it twice by a few pages, and closed for $86 instead of a full run.
- **Search for the same experiment.** One review found an existing copy and saved about $67.
- **Buy the part, train the rest.** At the same score threshold, an off-the-shelf table finder reached a recall of 0.699, against 0.379 for the team's own fine-tuned one.
- **Try another backbone before you add more data.** A different table model reached 0.684 after tuning. Five tuned versions of the older one stayed between 0.393 and 0.488. Its untuned score was 0.430.
- **Find a class of label faults by eye, then sweep with a script.** A person saw swapped axes in a few drawn pages. A script then showed that all 2,677 rows of that set had the fault.
- **Keep a repair that abstains.** A repair that acts only on a proven defect can stay, even when today's gain is zero. Count what it drops.
