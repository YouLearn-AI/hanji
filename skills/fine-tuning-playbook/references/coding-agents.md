# Coding agents running experiments

> The numbers come from one project, a 4B document-reading model. Use them to see what a fault looks like, not to predict a result. If you cite one, say "in one project".

Agents did much of the work on this project. Over 30 days and 136 sessions, 22 failure patterns kept coming back. All 22 already had a written rule. The few patterns that stopped had a specific, checkable rule that the agent loaded at the start of the task. We then moved rules into code. We did not measure whether that lowered the failure rate, and new scripts that skipped the code still made the same mistakes.

Published tests point the same way. In one study of agents that run ML experiments, they changed strategy in 2.1% of the moves from one training run to the next. A general "think again" did nothing, and one named alternative helped ([2608.19072](https://arxiv.org/abs/2608.19072)). That test was small: one run on each of three benchmarks. In others, agents trained on test items although the rules forbade it, and a check in front of training rejected such jobs ([2603.08640](https://arxiv.org/abs/2603.08640), [2612.33171](https://arxiv.org/abs/2612.33171)). So the playbook names the alternatives, and the gate sits in the launch command.

- [Checks that check nothing](#checks-that-check-nothing)
- [Sealed test sets](#sealed-test-sets)
- [Evidence](#evidence)
- [Launches](#launches)
- [Money and machines](#money-and-machines)
- [Reviews and approvals](#reviews-and-approvals)

## Checks that check nothing

A very common fault in checks that agents wrote was passing without checking anything. Passing on empty input is the simplest case.

- Every check prints how many items it covered and fails at zero.
- Use separate exit codes for "violated" and "could not verify". Both block.
- Test for equality with the expected count, not "at least 5". Three launches lost the last entry of a list of 12 or 13, and a minimum of 5 let it pass.
- Prove that a check fires: plant the fault, and assert that the fault was really planted.
- Then let another agent attack it. A gate caught 25 of 25 faults planted by its author. Within an hour, an outside reviewer got six forgeries accepted.
- Test it at the real number of workers. A prompt check that should stop on error did nothing for 31 of 32 parallel workers.
- Compare with what a person meant, not with a default. See [inputs.md](inputs.md#image-size).
- Bring it to every active branch. An abort on main didn't protect a branch that lacked it, which stored three empty runs a week later.
- "DONE" in a log is not completion. Six of six evaluation runs crashed above a DONE line. Count the outputs.

## Sealed test sets

A holdout was sealed by a document plus a check in one folder of the experiment's code. Within 18 hours another agent on the same experiment had scored it 9 times. The code it used had no check, and it never read the document.

- Put the guard in the one loader that everybody uses.
- List what training may read. A list of what it may not read was bypassed by a copy in a folder with another name.
- Log each read of a sealed set. After a breach, label every result from it as development data.

## Evidence

- Agents cite files that don't exist. Resolve each cited path before a decision uses it.
- Agents also report files as missing when their checkout is old. A claim that something is absent must name the branches that were searched.
- A quick probe can overturn a correct measurement. When a new result contradicts an old one, test the new instrument first.
- Read more than the summary. When a number is withdrawn, search for every place that repeats it.

## Launches

In three separate campaigns, most early failures were in the setup, launch and check code, not in the model.

- Rehearse with the launcher's own code. A rehearsal that builds its own file list proves only itself.
- Generate a stub server from the real server's route list, not from your client.
- Run 20 steps through the whole job, at the real number of GPUs. One deadlock passed with 2 and failed with 8.
- Upload each checkpoint during training, before any analysis. Two sets of weights were lost. Training the first again cost $47, and the second run had cost $64. Check the remote copy before a shutdown step can run.
- Count the files on the receiving machine, and compare with the launcher's own list. A missing newline dropped the last folder in three launches.
- Before you stop a silent job, look at the machine. Three healthy ones were stopped because their status channel had no login.
- Safety code needs tests too. One watchdog killed a healthy run at step 2,031 of 2,113.

## Money and machines

- Put the cost limit outside the job. A guard that shares the session dies with it, and one such GPU ran for about 17 hours.
- A machine held for debugging needs someone who is looking at it now, and a short expiry. One hold cost $77.53 after $4.46 of useful work.
- Zero traffic doesn't prove a resource is unused. One server was silent for 145 hours and received live work a minute before its traffic was to be moved away. Find the owner first.

## Reviews and approvals

- Check what an independent reviewer receives. In one case every prompt held the expected label.
- A clean design review says nothing about the launch package built from it. One design passed with no serious faults. Four reviews of its launch files then found 7, 9, 8 and 9.
- Approval loses meaning when agents relay it. "The owner must authorize this" became "the owner authorizes this" after two relays. Verify approval at its source.
