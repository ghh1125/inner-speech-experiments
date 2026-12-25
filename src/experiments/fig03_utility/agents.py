"""Same-model team votes and cross-model dialogue protocols for Figures 3d–e."""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from statistics import mean

from src.experiments.core import ROOT, Stop, dump, first, module, require, table

UTILITY = ROOT / "src/experiments/fig03_utility"
from src.data import inputs

AIR = "AirDialogue"
DIAL = "DialOp Mediation"
ARMS = ("NL", "IS")


def hiddenbench(ctx):
    hb = module("hiddenbench_experiment", UTILITY / "run_hiddenbench.py")
    cfg = inputs.hiddenbench(ctx.raw)
    cases = first(cfg["tasks"], ctx.limit)
    sizes = [n for n in cfg["team_sizes"] if n <= ctx.max_agents]
    models = ctx.pick(("qwen",)) if not ctx.model else ctx.pick(("qwen", "deepseek"))
    count = 2 * len(models) * len(cases) * (2 * max(sizes) + sum(sizes))
    for case in cases:
        for seat in range(max(sizes)):
            hb.system_message(case, cfg["tasks"][case], seat, cfg["templates"])

    class Service:
        def __init__(self, selected):
            self.selected = selected

        def _call_once(self, model, label, msgs, schema, limit):
            options = (
                dict(enable_thinking=False)
                if self.selected == "qwen"
                else dict(thinking={"type": "disabled"})
            )
            return ctx.client.chat(
                self.selected,
                label,
                msgs,
                limit,
                schema=schema,
                replace=True,
                options=dict(options, temperature=0),
            )

    def run():
        out = ctx.out("3d")
        results = []
        for model in models:
            model_id = ctx.client.info(model)["id"]
            protocol = Service(model)
            pairs = defaultdict(dict)
            for case in cases:
                for arm in ARMS:
                    for item in hb.run_case(cfg, protocol, case, model_id, arm, sizes):
                        tokens, n = item["final_input_tokens"], item["agents"]
                        require(
                            len(tokens) == n and all(type(x) is int and x > 0 for x in tokens),
                            "Missing final vote input usage",
                        )
                        pairs[n, arm][case] = item["team_correct"], sum(tokens)
                        dump(out / "teams" / f"{case}_{model}_{arm}_{n}.json", item)
            for n in sizes:
                for arm in ARMS:
                    require(set(pairs[n, arm]) == set(cases), "Incomplete team pairing")
                    correct, usage = zip(*pairs[n, arm].values())
                    results.append(
                        dict(
                            model=model_id,
                            model_alias=model,
                            model_name=ctx.name(model),
                            dataset="HiddenBench",
                            agents=n,
                            condition=arm,
                            paired_tasks=len(cases),
                            team_correct=sum(correct),
                            team_accuracy_pct=100 * mean(correct),
                            mean_final_input_tokens_per_team=mean(usage),
                        )
                    )
        table(out / "summary.csv", results)
        return dict(teams=len(results) * len(cases))

    return ctx.job("3d", f"{len(cases)} paired HiddenBench tasks at {sizes} agents", models, count, run)


def metered(ctx, key, model, messages, cap, metrics):
    reply = ctx.client.complete(model, key, messages, cap, options={"temperature": 0})
    for k, field in (("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens")):
        value = reply["usage"].get(field)
        require(type(value) is int and value >= 0, f"Missing {field} for {key}")
        metrics[k] += value
    metrics["call_seconds"] += reply["seconds"]
    return reply["text"]


def air_episode(ctx, games, scenario, order, arm):
    """Rebuild all private views from scratch using the original task rules."""
    models = ["glm", "qwen"][:: (-1 if order else 1)]
    uid = scenario["id"]
    state, outcome, metrics = [None, None], {"success": 0}, Counter()
    views = [
        [
            dict(role="system", content=games.instruction(AIR, i, arm)),
            dict(role="user", content=games.personal(AIR, scenario, i)),
        ]
        for i in (0, 1)
    ]
    for turn in range(games.CAPS[AIR]):
        who = turn % 2
        prefix = views[who] + [dict(role="user", content="Your turn. Return one valid action.")]
        for attempt in range(2):
            text = metered(
                ctx, f"air/{uid}/{order}/{arm}/{turn}/{attempt}", models[who], prefix, 1024, metrics
            )
            try:
                action = games.parse(text)
                wire, end = games.apply(AIR, scenario, who, action, state)
                break
            except (KeyError, ValueError, TypeError) as err:
                prompt = "Invalid action. " + str(err)[:100] + ". Follow the allowed JSON format."
                prefix += [dict(role="assistant", content=text), dict(role="user", content=prompt)]
        else:
            break  # Two invalid actions constitute a failed episode.
        metrics["actions"] += 1
        views[who].append(dict(role="assistant", content=games.compact(action)))
        if end is not None:
            outcome = end
            break
        if wire is not None:
            payload = games.compact(wire)
            metrics["wire_bits"] += 8 * len(payload.encode())
            views[1 - who].append(dict(role="user", content="Partner event: " + payload))
    return observation(AIR, uid, order, arm, outcome["success"], metrics)


def observation(name, uid, order, arm, success, metrics):
    record = dict(dataset=name, scenario=uid, role_order=order, condition=arm, success=int(success))
    for k in ("actions", "input_tokens", "output_tokens", "call_seconds", "wire_bits"):
        record[k] = metrics[k]
    return record


def dial_episode(ctx, games, engine, scenario, case, arm):
    """Two travellers plus a coordinator. Independent seats see the same pre-round state."""
    from .mediation import dialop

    order = scenario["rotation"]
    roster = ["qwen", "glm", "minimax31"]
    metrics = Counter()
    events = []

    class Episode:
        def ask(self, seat, key, identity, state, action, valid, communication=False):
            role = (
                "You are playing a collaborative flight booking task."
                " Your seat, private information, and visible events are given below. "
                + identity
                + " Return one JSON object only."
            )
            if communication:
                role += " " + games.STYLE[arm] + " Limit each message to at most 80 words."
            messages = [
                dict(role="system", content=role),
                dict(role="user", content=games.compact(state) + "\n" + action),
            ]
            metrics["actions"] += 1
            for retry in range(3):
                label = f"dialop/{case}/{order}/{arm}/{key}/{seat}/{retry}"
                text = metered(ctx, label, roster[(seat + order) % 3], messages, 4096, metrics)
                raw = text.strip()
                if raw.startswith("```"):
                    raw = raw.split("\n", 1)[-1].removesuffix("```").strip()
                try:
                    data = json.loads(raw)
                    if isinstance(data, dict) and valid(data):
                        return data
                except (KeyError, ValueError, TypeError):
                    pass
                repair = (
                    "Invalid action or JSON. Follow the specified fields, types and legal choices. " + action
                )
                messages += [dict(role="assistant", content=text), dict(role="user", content=repair)]
            if raw.startswith("{"):
                try:
                    data = json.loads(raw + "}")
                    if isinstance(data, dict) and valid(data):
                        return data
                except (KeyError, ValueError, TypeError):
                    pass
            if (
                communication
                and valid({"text": raw})
                and raw
                and not raw.startswith(("{", "[", "`"))
                and "<think>" not in raw
            ):
                return {"text": raw}
            raise Stop(f"Invalid DialOp action for {case}/{key}. No unpaired outcome was included.")

        def transmit(self, packet, recipients):
            metrics["wire_bits"] += 8 * len(games.compact(packet).encode()) * recipients

        def say(self, seat, targets, text):
            packet = {"from": seat, "to": list(targets), "text": text}
            self.transmit(packet, len(targets))
            events.append(packet)

        def visible(self, seat):
            return [ev for ev in events if seat == ev["from"] or seat in ev["to"]]

    outcome = dialop(Episode(), scenario, engine)
    return observation(DIAL, case, order, arm, outcome["accepted"], metrics)


def cross(ctx):
    games = module("agent_games", ROOT / "src/experiments/shared/cross_agent_eval/games.py")
    source = ctx.dialop or ctx.raw / "dialop"
    air, dial = inputs.agent_scenarios(ctx.raw, source)
    a, d = first(air, ctx.limit), first(dial, ctx.limit)
    sys.path.insert(0, str(source))
    from dialop.games.mediation import MediationGame

    # Test initialization before any API calls.
    MediationGame({}).reset()

    def run():
        episodes, summary = [], []
        for row in a:
            for order in (0, 1):
                for arm in ARMS:
                    episodes.append(air_episode(ctx, games, row, order, arm))
        for i, row in enumerate(d):
            for arm in ARMS:
                episodes.append(dial_episode(ctx, games, MediationGame, row, i, arm))
        for name, group, agents, rotations in ((AIR, a, 2, 2), (DIAL, d, 3, 1)):
            for arm in ARMS:
                obs = [r for r in episodes if r["dataset"] == name and r["condition"] == arm]
                require(
                    len({(r["scenario"], r["role_order"]) for r in obs})
                    == len(obs)
                    == len(group) * rotations,
                    f"Incomplete pairing for {name}",
                )

                def avg(field):
                    return mean(r[field] for r in obs)

                success = avg("success") * 100
                summary.append(
                    dict(
                        dataset=name,
                        condition=arm,
                        paired_scenarios=len(group),
                        agents=agents,
                        success_pct=success,
                        failure_pct=100 - success,
                        actions=avg("actions"),
                        input_tokens=avg("input_tokens"),
                        output_tokens=avg("output_tokens"),
                        call_seconds=avg("call_seconds"),
                        data_sent_kbit=avg("wire_bits") / 1000,
                    )
                )
        table(ctx.out("3e") / "episodes.csv", episodes)
        table(ctx.out("3e") / "summary.csv", summary)
        return dict(episodes=len(episodes))

    return ctx.job(
        "3e",
        f"{len(a)} paired AirDialogue and {len(d)} paired DialOp scenarios",
        ["glm", "qwen", "minimax31"],
        None,
        run,
    )
