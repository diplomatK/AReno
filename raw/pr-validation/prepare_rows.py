from pathlib import Path
import json
import sys

from transformers import AutoTokenizer

model, data = map(Path, sys.argv[1:3])
tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
rows = []
for index in range(24):
    topic = ("astronomy", "botany", "physics", "writing")[index % 4]
    stem = f"Example {index + 1}. Explain how to gather evidence in {topic}, compare observations, and describe uncertainty."
    explanation = " Start with a testable question. Record each observation and label the source. Compare results across repeated measurements and discuss plausible explanations."
    encoded = tokenizer.encode(stem + explanation * 24, add_special_tokens=False)
    tokens = encoded[:255] + [tokenizer.eos_token_id]
    assert len(tokens) == 256
    rows.append({"tokens": tokens, "prompt_mask": [True] * 64 + [False] * 192})
data.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
