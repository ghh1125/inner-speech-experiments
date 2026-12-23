"""Generate one BabelTele message per source independently of downstream questions."""

from src.experiments.core import PROMPT, Stop, require, sha


def encode(client, model, text, cap=None):
    """One message per distinct source, blind to its questions and to the reference answer."""
    cap = cap or min(16384, max(768, len(text.encode()) // 2 + 512))
    prompt = PROMPT + "\n" + text
    for size in sorted({cap, max(cap, 16384), max(cap, 32768), max(cap, 65536), max(cap, 128000)}):
        answer = client.chat(model, "encode/" + sha(text), prompt, size)
        if answer["finish"] != "length":
            require(
                answer["finish"] == "stop" and answer["text"] and not answer["refusal"],
                f"Missing generation for {model}, source {sha(text)}",
            )
            return answer["text"]
    raise Stop(f"Generation still truncated at {size} tokens for {model}, source {sha(text)}")
