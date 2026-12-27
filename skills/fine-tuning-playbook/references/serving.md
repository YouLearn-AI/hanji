# Serving, post-processing and cost

> The numbers come from one project, a 4B document-reading model. Use them to see what a fault looks like, not to predict a result. If you cite one, say "in one project".

- [Test in the setup you ship](#test-in-the-setup-you-ship)
- [Speculative decoding](#speculative-decoding)
- [Deterministic output](#deterministic-output)
- [Your own code after the model](#your-own-code-after-the-model)
- [Repair code can hide the model](#repair-code-can-hide-the-model)
- [Speed and cost claims](#speed-and-cost-claims)

Engine behavior changes between versions. Confirm each point on yours.

## Test in the setup you ship

A serving change can reverse a comparison. On one small checkbox set the candidate led by 0.053 on the standard engine and trailed by 0.050 on the shipped one (three runs each on the standard engine).

A new engine version with compiled graphs dropped box-matched accuracy from 0.778 to 0.098 on 130 pages, and text from 0.785 to 0.587. A second try, with the compiler only, scored 0.107 on boxes and 0.990 on text on one page. A text-only check would have passed it. Test every output type, not one.

For a new model family, compare the server with a plain reference such as Transformers on a few items. Two hybrid models scored 0.34 and 0.38 through the server, where an older model scored 0.87. With speculation off, one of them matched the Transformers output at 0.99 on six crops. The engine version had a state bug.

## Speculative decoding

- N-gram speculation reuses earlier output to guess the next tokens. It is often called lossless. On our stack, changing only the source of its guesses changed the output on 7 of 8 pages. We did not show a loss in accuracy on our production model. On the hybrid models above, it destroyed the text.
- In the engine version we used, all requests shared the table of guesses, so a page's output could depend on earlier requests.
- It is not a repetition guard. It is fastest inside a loop.
- Rank settings by finished, valid items per minute. One configuration gave 14% more tokens per second and took 17% longer on the same pages, because it wrote more runaway text.
- Benchmarks that repeat the same pages flatter it.
- Before you train a draft model, measure how many tokens it gets accepted on your own output. An off-the-shelf one gave 1.09 times the speed of no speculation.

## Deterministic output

Turning off any single suspect left 17 to 19 of 20 pages unstable. Two causes were each enough: shared speculation state, and kernels whose result depends on the batch. Turning both off gave 20 of 20 stable pages. The same 20 pages then took 3.1 times as long, probably an overestimate, because the test repeated its pages.

Later, a separate table per request plus deterministic kernels kept speculation on, with 64 of 64 identical outputs on 5 pages at concurrency 4. That was one replica. We did not prove it across replicas.

*Lesson:* when every one-at-a-time test fails, turn off all suspects together, then add them back.

Determinism makes comparisons cleaner. It also makes a bad page permanently bad, so change the retry policy with it.

## Your own code after the model

**Symptom.** Text accuracy was behind another system, while a word score that ignores order was clearly ahead.
**Wrong explanation.** The model reads worse.
**Cause.** Our code re-sorted the model's blocks and grouped them by type. The order the model had written was better.
**Result.** Keeping the model's order moved text accuracy from 0.781 to 0.875 on 400 pages, interval [+0.076, +0.114], with the same weights. 245 pages improved and 56 got worse.

*Check:* score the raw output and the bytes the API returns on the same items. When an order-free metric is fine and an order-sensitive one is not, look for a sort.

Other losses in our own code:

- A deduplication step deleted correct repeated rows. One receipt had 17 rows in the parse and 9 in the output.
- On receipts, a rule that every value must appear word for word in the source removed about 19 correct values for each error it caught.
- A whitespace clean-up flattened table rows on every field-extraction request.

Count rows at every stage.

**An "extra" feature that replaced text.** An optional table step was described as adding cell boxes only. With the option on, it replaced the tables themselves. A test looked at two scores and missed that 38 of 83 tables served in this mode had changed text. It ran for five days. *Do this:* test an optional feature with the option on, and list every output field that it changes.

## Repair code can hide the model

Rules that repair broken output fire only when they detect a break. A better model can trigger them less often and lose its lead.

| | Raw table score | Final score |
|---|---|---|
| Current model, 41 table pages | 0.471 | 0.766 |
| Newer model | 0.595 | 0.736 |

The last gap may be noise. The lost lead is the point. The newer model was also worse on some other text, so it was not shipped. We traced the missing trigger on only three pages of a related test.

It can also hide a loss: one format check fell from 0.990 to 0.965 raw, while the final score was a statistical tie (0.990 to 0.985).

*Do this:* report the raw score, the final score and how often each repair fired. Run the post-processing again for every candidate. Repair only output that you can prove is defective. In an offline test on seven outside pages, a rebuild that passed schema checks still lowered entry F1 from 0.856 to 0.498.

## Speed and cost claims

- **FP8 KV cache** passed its correctness test and then lost 10% of throughput at concurrency 8 and 25% at 32, on one H100 with a 4B model. FP8 weights gave no gain on normal pages and more invalid output.
- **Idle time** dominated cost per page at low traffic: 82 times the figure for a fully used GPU. A health check every few minutes was enough to stop scale-to-zero.
- **Slowest pages:** 6 of 346 (one request at a time) were slow because of retries and fallbacks, not cold starts. They did not explain p95. Tag each request with its route before you buy warm capacity.
- **Pages per second** needs its concurrency and document shape. The same fleet gave 1.5 for one 185-page document and 6.3 for single pages sent 64 at a time.
- **A cheaper GPU:** one we tried cost 9% less per minute and had 27% worse p95, at one request at a time. Compare cost per finished page and p95, not price per minute.
- **Load tests:** run the candidate first. One test spent 12.5 hours on the baseline and was stopped before it reached the candidate.
- **Rare crashes:** make the old version crash first. Zero crashes in both versions proves nothing.
- **Accepted flags:** a server accepted a graph flag and started. Then graph capture failed and requests timed out. The counter of graphs used stayed at zero. Check the counter.
