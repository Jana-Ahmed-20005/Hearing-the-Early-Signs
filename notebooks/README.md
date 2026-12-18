# notebooks — the GPU steps, in run order

Run on Kaggle with a T4. Each one downloads its outputs as a zip; drop those
into `outputs/<dataset>/`.

| # | notebook | time | needs attached |
|---|---|---|---|
| 1 | `1_ctc_and_wavlm.ipynb` | ~45 min | the corpus |
| 2 | `2_whisper_asr.ipynb` | 1–4 h | the corpus, `pause-adapter`, this repo |
| 3 | `3_features_from_asr.ipynb` | ~10 min | notebook 2 output, this repo |
| 4 | `4_train_lora_large_v3.ipynb` | 4–6 h | `finetune-manifest` — **optional** |
| 5 | `5_fusion_and_classification.ipynb` | seconds | notebooks 1 and 3 output, this repo |

Notebook 5 needs **no GPU**; it is a notebook only so its outputs land beside
the others. `python src/model/train.py` does the same thing locally.

Notebook 4 is optional: it asks whether the same LoRA recipe does better on
large-v3 than it did on small. The answer is a result either way, and the
submission does not depend on it.

Notebooks 2, 3 and 5 **import** from `src/` rather than carrying their own
copy of the rule they apply — the loop guard, the feature extractor, the
fusion code. Attach this repository as a Kaggle dataset and they resolve it
themselves. Pasting the code back in is how the notebook and the evaluation
end up scoring by two different rules.

## Two things that will bite you if you change them

**Notebook 2 clears Whisper's suppress list.** Whisper ships 88 token ids
that `generate()` sets to `-inf`, and `(`, ` (` and `)` are among them. With
the list in place the fine-tuned model *cannot* emit `(pause)` no matter how
well it learned to — the fine-tune looks like a total failure while working
perfectly. Clearing `model.config` alone does nothing; `generate()` reads
`model.generation_config`, which loads separately. Notebook 2 clears both.

**Notebook 3 repairs word timestamps before measuring anything.** Whisper's
chunked pipeline restarts its clock at a chunk boundary, so 177 of 1200
recordings contain a point where time runs backwards, by 3.7 s at the median.
Notebook 3 splits the word list into rising runs and refuses to measure
across a break, rather than forcing the clock forward — which agrees with the
CTC timings just as well (rho 0.773 either way) but silently swallows a
median of 38 s per affected recording.
