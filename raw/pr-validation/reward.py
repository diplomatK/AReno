def reward_fn(record):
    text = record.final_answer or record.completion
    return float("4" in text or "seven" in text.lower())
