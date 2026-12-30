"""Build fixed token windows from public science dialogs. Never export text."""
import hashlib
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

model, source, out = map(Path, sys.argv[1:])
tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
digest = hashlib.sha256()
rows, targets, audit = [], set(), []
with source.open('rb') as f:
    for i, raw in enumerate(f):
        digest.update(raw)
        if len(rows) == 28 or i % 1501:
            continue
        convo = json.loads(raw)['conversations']
        if len(convo) < 2 or [x['from'] for x in convo[:2]] != ['human', 'assistant']:
            continue
        prompt, answer = [tok.encode(x['value'], add_special_tokens=False) for x in convo[:2]]
        if len(prompt) < 64 or len(answer) < 192:
            continue
        target = tuple(answer[:192])
        if target in targets:
            continue
        targets.add(target)
        row = dict(tokens=prompt[-64:] + list(target), prompt_mask=[True]*64 + [False]*192)
        rows.append(json.dumps(row)+'\n')
        audit.append(dict(line=i+1, sha256=hashlib.sha256(rows[-1].encode()).hexdigest()))
assert len(rows) == len(targets) == 28, len(rows)
for name, seq in [('train', rows[:24]), ('continuation', rows[24:])]:
    (out / (name+'.jsonl')).write_text(''.join(seq))
(out/'inputs.json').write_text(json.dumps(dict(source_sha256=digest.hexdigest(), rows=audit), indent=2)+'\n')
print(digest.hexdigest(), len(targets))
