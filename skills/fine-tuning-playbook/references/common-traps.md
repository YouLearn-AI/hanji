# Common traps in training libraries

> These are general traps, not results from our project, except where a line says so. Library defaults change. Check yours in the docs of the installed version.

| Trap | What you see | Cheap check |
|---|---|---|
| The padding token is also the stop token, and the collator masks both | Answers never end | Look for the stop token among the trained tokens of one row (`check_batch.py`) |
| The chat template already adds the start token, and the tokenizer adds a second one | A quality gap between training and serving | Compare token ids with the server's. The [Transformers docs](https://huggingface.co/docs/transformers/main/en/chat_templating) say to set `add_special_tokens=False` when you tokenize templated text |
| Long rows are cut without an error. TRL's `SFTConfig` has a default [`max_length` of 1024](https://github.com/huggingface/trl/blob/main/trl/trainer/sft_config.py) | Answers stop in the middle, or never learn to end | Print the share of cut rows over the whole file. Decide what happens to them |
| Packed rows can see each other | Packed training is worse than unpacked | Check that your attention backend supports packing. Compare the loss of one row alone and packed |
| More GPUs with the same accumulation steps | A larger batch, fewer updates, a high loss | Print GPUs x batch x accumulation, and count optimizer updates |
| A resumed run restarts the learning-rate schedule | A jump in loss after the resume | Log the learning rate before and after |
| Steps are skipped because of overflow or `NaN` | The job ends well, but little changed | Log the gradient norm and skipped steps. Stop on several zeros or `NaN` in a row |
| An adapter is merged into a quantized base, or saved without its extra trained layers | Good output in the trainer, bad output from the server | Give trainer, export and server the same five inputs |
| Small data and several epochs, and only the last checkpoint is scored | Training loss near zero, held-out loss rising | Score the best held-out checkpoint next to the last |
| Audio arrives at the wrong sample rate, or images at another size or normalisation | High error on clean input | Print the shape and range of one real model input |
| A model judge prefers long answers, or its version changes | Judge scores rise, people see no gain | Pin the version, swap the order, add a long wrong answer |
| A narrow training set weakens other skills or refusals | The target improves, other requests break | Score a small fixed set of general and safety prompts on each candidate |
| The format you train is not the format your server parses | Good text, but tool calls or fields come back empty | Send one trained answer through the real server's parser |
| A shortcut in the data, such as camera, length or template | High test score, failure on new sources | Score by source, and hold out a whole source |
