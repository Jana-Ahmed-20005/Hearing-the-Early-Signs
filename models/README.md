# models

## `pause_adapter/` — the LoRA adapter

18 MB. Rank 32, alpha 64, on `q_proj` and `v_proj` of
`openai/whisper-small`. Three epochs over 1425 thirty-second windows,
learning rate 1e-3, on a Kaggle T4.

What it was trained to do is narrower than it looks: **emit a token where a
silence happened.** A silence with no token cannot be timestamped, counted or
compared, so the target transcripts carry `(pause)` and `(long pause)` where
the human transcriber wrote a duration.

It works. On the held-out recordings it writes pause markers at 1.10x the
human rate, and the gaps between its own word timestamps agree with that
markup at Spearman 0.835.

| | WER | CER | filler recall |
|---|---|---|---|
| whisper-small, no fine-tune | 0.412 | 0.217 | 0.083 |
| whisper-small + this adapter | **0.198** | **0.115** | **0.786** |

Loading it:

```python
from transformers import WhisperForConditionalGeneration
from peft import PeftModel

m = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")
m = PeftModel.from_pretrained(m, "models/pause_adapter").merge_and_unload()

# Without this the adapter is useless: "(" is a suppressed token.
for h in (m.generation_config, m.config):
    h.suppress_tokens, h.begin_suppress_tokens = [], []
    h.forced_decoder_ids = None
```

The base model must be `openai/whisper-small`. `adapter_config.json` records
that, and notebook 2 refuses to run on a mismatch rather than failing later
with something obscure.
