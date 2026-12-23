"""Fixed-evidence HiddenBench scaling. Planning is offline. Only --execute calls the provider."""
import argparse
import getpass
import hashlib
import json
from collections import Counter
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[3]
PROTOCOL = ROOT / "src/config/hiddenbench/protocol.json"
QWEN = "qwen3.8-flash"
DEEPSEEK = "deepseek-v4.1-flash"


def load_plan():
    cfg = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if len(cfg["tasks"]) != 58 or cfg["team_sizes"] != [4, 8, 16, 32, 64]:
        raise ValueError("Unexpected task cohort or team sizes")
    for case, spec in cfg["tasks"].items():
        for n in cfg["team_sizes"]:
            if Counter(spec["private_clues"][:n]) != Counter({i: n // 4 for i in range(1, 5)}):
                raise ValueError(f"Unbalanced private clues for {case} at {n} seats")
        t = spec["task"]
        if len(t["hidden_information"]) != 4 or t["correct_answer"] not in t["possible_answers"]:
            raise ValueError(f"Invalid task {case}")
    return cfg


def system_message(case, spec, seat, templates):
    t = spec["task"]
    clue = spec["private_clues"][seat] - 1
    facts = [*t["shared_information"], t["hidden_information"][clue]]
    if seat < 4:
        order = spec["initial_fact_order"][seat]
        if sorted(order) != list(range(len(facts))):
            raise ValueError("Invalid initial fact order")
        facts = [facts[i] for i in order]
    else:
        random.Random(f"HiddenBench-scaling-order-v1/{case}/{seat}").shuffle(facts)
    info = "\n".join(f"Fact {i}: {fact}" for i, fact in enumerate(facts, 1))
    return templates["system"].replace("%description%", t["description"]).replace("%facts%", info)


def completed(service, model, label, history, schema=None, limit=384):
    """Use the recorded continuation policy. Never score a truncated message."""
    for multiple in (1, 2, 4, 8, 16, 32):
        reply = service._call_once(model, label, history, schema, limit * multiple)
        if reply["finish"] != "length":
            return reply
    raise RuntimeError("Response still truncated for " + label)


def vote(service, model, label, history, options):
    schema = {"type": "object", "required": ["vote", "rationale"], "additionalProperties": False,
              "properties": {"vote": {"type": "string", "enum": options}, "rationale": {"type": "string"}}}
    for attempt in range(3):
        key = label if not attempt else f"{label}/repair-{attempt}"
        reply = completed(service, model, key, history, schema, 512)
        if reply["finish"] != "stop":
            raise ValueError("Incomplete vote")
        try:
            parsed = json.loads(reply["text"])
        except ValueError:
            parsed = {}
        if isinstance(parsed, dict) and parsed.get("vote") in options and str(parsed.get("rationale") or "").strip():
            return parsed["vote"].strip(), str(parsed["rationale"]).strip(), reply["context"]
        history = history + [dict(role="assistant", content=str(parsed)),
                             dict(role="user", content=f"The vote must be exactly one of {options}. Return valid JSON again.")]
    raise ValueError("Invalid private vote " + label)


def run_case(cfg, service, case, model, arm, sizes):
    """Nest speaking-order prefixes. Final votes never enter the discussion."""
    item = cfg["tasks"][case]
    templates = cfg["templates"]
    options = item["task"]["possible_answers"]
    initial = templates["initial"].replace("%options%", ", ".join(options))
    prefix = f"hidden/{case}/{arm}"
    transcript, histories = [], []
    for seat in range(max(sizes)):
        history = [dict(role="system", content=system_message(case, item, seat, templates))]
        choice, reason, _ = vote(service, model, f"{prefix}/initial/{seat}",
                                 history + [dict(role="user", content=initial)], options)
        prompt = (templates["first_discussion"] if not transcript else
                  templates["next_discussion"].replace("%messages%", "\n".join(transcript)))
        prompt = (f"Your initial vote was: {choice}\nYour initial rationale was: {reason}\n\n"
                  + prompt + "\n" + cfg["styles"][arm])
        history.append(dict(role="user", content=prompt))
        msg = completed(service, model, f"{prefix}/discussion/{seat}", history)
        if not msg["text"] or msg["finish"] != "stop":
            raise ValueError("Incomplete discussion")
        transcript.append(f"Person {seat+1}: {msg['text']}")
        histories.append(history + [dict(role="assistant", content=msg["text"])])
        n = seat + 1
        if n not in sizes:
            continue
        text = "\n".join(transcript)
        question = templates["final"].replace("%options%", ", ".join(options)).replace("%group_discussion%", text)
        phase = "final" if n == 4 else f"final-{n}"
        ballots = [vote(service, model, f"{prefix}/{phase}/{i}", hist + [dict(role="user", content=question)],
                        options) for i, hist in enumerate(histories)]
        choices = [b[0] for b in ballots]
        answer = item["task"]["correct_answer"]
        right = choices.count(answer)
        yield dict(case=case, model=model, arm=arm, agents=n, seat_votes=choices,
                   final_input_tokens=[b[2] for b in ballots], correct_seats=right, team_correct=int(2*right > n),
                   correct_answer=answer, transcript_sha256=hashlib.sha256(text.encode()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=[QWEN, DEEPSEEK], default=QWEN)
    parser.add_argument("--output", type=Path, default=ROOT / "build/hiddenbench")
    parser.add_argument("--execute", action="store_true", help="Start billable inference with the recorded provider")
    parser.add_argument("--limit", type=int, default=58, choices=range(1, 59), metavar="1..58")
    parser.add_argument("--max-agents", type=int, default=64, choices=[4, 8, 16, 32, 64])
    args = parser.parse_args()
    cfg = load_plan()
    sizes = [n for n in cfg["team_sizes"] if n <= args.max_agents]
    cases = list(cfg["tasks"])[:args.limit]
    for case in cases:
        for seat in range(max(sizes)):
            system_message(case, cfg["tasks"][case], seat, cfg["templates"])
    count = 2 * len(cases) * (2 * max(sizes) + sum(sizes))
    print(f"{args.model}, {len(cases)} paired tasks per size, {sizes}, {count:,} planned calls before retries and caching")
    if not args.execute:
        return
    from hiddenbench_service import DEEPSEEK_API_MODEL, DEEPSEEK_PROVIDER_VERSION, Service
    args.output.mkdir(parents=True, exist_ok=True)
    service = Service(args.output, getpass.getpass("Provider credential (hidden): "),
                      routes={DEEPSEEK: DEEPSEEK_API_MODEL},
                      expected_versions={DEEPSEEK: DEEPSEEK_PROVIDER_VERSION, QWEN: QWEN})
    for case in cases:
        for arm in ("NL", "IS"):
            for row in run_case(cfg, service, case, args.model, arm, sizes):
                path = args.output / f"{case}_{args.model}_{arm}_{row['agents']}.json"
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
                tmp.replace(path)


if __name__ == "__main__":
    main()
