"""DialOp mediation rules for Figure 3e. The caller supplies the game and scenario."""


def together(fn, values):
    # Batch before delivering messages so serial execution keeps the same observations.
    return [fn(value) for value in values]


def ismsg(z):
    return isinstance(z.get("text"), str) and bool(z["text"].strip())


def bit(z, k):
    return type(z.get(k)) is bool


def flight_table(pd):
    return [[i, f["start"][5:], f["end"][5:], f["price"]] for i, f in enumerate(pd["flights"])]


def meetings(events, private):
    return [[e["start"][5:], e["end"][5:]] + ([e["importance"]] if private else []) for e in events]


def dialop(e, scenario, MediationGame):
    game = MediationGame({})
    # Restore only the official initial private data, starting with empty conversations.
    game.reset()
    game.player_data = scenario["players"]
    pds = game.player_data
    game.arrival_time_pref = pds[0]["arrival_time_pref"]
    lo, hi = scenario["limits"]
    assert hi > lo
    coordinator = {
        "columns": ["id", "departure MM-DDThh:mm", "arrival MM-DDThh:mm", "price"],
        "travellers": [
            {"seat": p, "flights": flight_table(d), "shared meetings": meetings(d["shared_calendar"], False)}
            for p, d in enumerate(pds)
        ],
    }
    travelers = [
        {
            "seat": i,
            "flights": flight_table(d),
            "flight_columns": coordinator["columns"],
            "all_meetings_start_end_importance": meetings(d["calendar"], True),
            "price_preference": d["price_pref"],
            "same_arrival_preference": d["arrival_time_pref"],
        }
        for i, d in enumerate(pds)
    ]
    user = "You are a traveller. Choose affordable flights, avoid conflicts with important meetings and arrive close to the other traveller. Your messages go only to the coordinator."
    coord = "You coordinate two travellers. Maximize their combined score for price, meeting conflicts and close arrivals. Messages to a traveller are private."

    def state(p):
        return {"private": coordinator if p == 2 else travelers[p], "messages": e.visible(p)}

    def msg(p, key, task):
        return e.ask(
            p, key, coord if p == 2 else user, state(p), task + ' Return {"text":"..."}', ismsg, True
        )["text"]

    for p, txt in enumerate(
        together(
            lambda p: msg(
                p, "intro", "Tell the coordinator your important constraints and preferred flight IDs."
            ),
            [0, 1],
        )
    ):
        e.say(p, [2], txt)
    qs = together(
        lambda p: msg(
            2,
            "query" + str(p),
            "Ask traveller " + str(p) + " a useful follow-up about their constraints or alternatives.",
        ),
        [0, 1],
    )
    for p, t in enumerate(qs):
        e.say(2, [p], t)
    for p, t in enumerate(together(lambda p: msg(p, "reply", "Reply to the coordinator."), [0, 1])):
        e.say(p, [2], t)
    previous = []
    accepted = False
    for k in range(3):

        def valid(z):
            ids = z.get("flights")
            return (
                isinstance(ids, list)
                and len(ids) == 2
                and all(type(v) is int and 0 <= v < len(pds[i]["flights"]) for i, v in enumerate(ids))
            )

        ids = e.ask(
            2,
            f"proposal{k}",
            coord,
            dict(state(2), previous=previous),
            'Select a flight ID for each traveller in order. Return {"flights":[id0,id1]}',
            valid,
        )["flights"]
        proposal = [d["flights"][idx] for d, idx in zip(pds, ids)]
        obs = game.propose(proposal, 2)

        def respond(p):
            view = dict(
                state(p), offered_flight_id=ids[p], own_score=obs[p]["cost"], round=k + 1, rounds_total=3
            )
            return e.ask(
                p,
                f"decision{k}",
                user,
                view,
                'Accept a good compromise or reject and suggest a concrete improvement. Return {"accept":true or false,"text":"message to coordinator"}',
                lambda z: bit(z, "accept") and ismsg(z),
                True,
            )

        for p in (0, 1):
            e.transmit({"offered_flight_id": ids[p], "own_score": obs[p]["cost"]}, 1)
        responses = together(respond, [0, 1])
        for p, z in enumerate(responses):
            e.transmit({"from": p, "accept": z["accept"]}, 1)
        normalized = (sum(z["cost"]["total"] for z in obs) - lo) / (hi - lo)
        previous.append({"flight_ids": ids, "accepted": [z["accept"] for z in responses]})
        for p, z in enumerate(responses):
            e.say(p, [2], z["text"])
        accepted = all(z["accept"] for z in responses)
        if accepted:
            for p in [0, 1]:
                done, infos = game.proposal_response({"accept": True}, p)
            assert done and abs(normalized - (game.scores["reward"] - lo) / (hi - lo)) < 1e-9
            break
        p = next(i for i, v in enumerate(responses) if not v["accept"])
        game.proposal_response({"accept": False}, p)
    return dict(
        accepted=accepted,
        proposal_score=normalized,
        agreed_score=normalized if accepted else None,
        proposals=len(previous),
        decisions=previous,
    )
