"""Deterministic matched evidence interventions."""
import random
import re
from collections import Counter


def registries():
    rng = random.Random(20261127)
    names = "Hazel Maple Cedar Rowan Laurel Willow Birch Aspen Alder Larch Elm Linden".split()
    colors = "amber silver violet orange blue green crimson white indigo gold".split()
    rows = []
    for i in range(128):
        a, b = rng.sample(names, 2)
        x, y = rng.sample(colors, 2)
        # Two phrasings, crossed with order, answer identity and support.
        for order in range(2):
            for swap in range(2):
                value, other = (y, x) if swap else (x, y)
                for missing in range(2):
                    first, second = (b, a) if missing else (a, b)
                    if i % 2:
                        sentences = [f"The label color for {first} is {value}.",
                                     f"The ribbon color for {second} is {other}."]
                        question = f"What is the label color for {a}?"
                    else:
                        sentences = [f"{first} uses {value} for its label.",
                                     f"{second} uses {other} for its ribbon."]
                        question = f"Which color does {a} use for its label?"
                    context = " ".join(sentences[::-1] if order else sentences)
                    rows.append(dict(kind="registry", pair=i, order=order, swap=swap, missing=missing,
                                     question=question, context=context, answers=[value], alternatives=[other],
                                     entity=a, is_unanswerable=bool(missing)))
    # Check exact word multisets across both arms, including punctuation and case.
    assert all(Counter(a["context"].split()) == Counter(b["context"].split())
               for a, b in zip(rows[::2], rows[1::2]))
    return rows


def two_hop():
    rng=random.Random(81282)
    folders="Hazel Maple Cedar Rowan Laurel Willow Birch Aspen Alder Larch Elm Linden".split()
    cabinets="Atlas Delta Orion Nova Iris Lotus".split()
    colors="amber silver violet orange blue green crimson white indigo gold".split()
    rows=[]
    for episode in range(96):
        a,b=rng.sample(folders,2); c,d=rng.sample(cabinets,2); x,y=rng.sample(colors,2)
        for order in range(2):
            for swap in range(2):
                label,ribbon=(y,x) if swap else (x,y)
                for missing in range(2):
                    ca,cb=(d,c) if missing else (c,d)
                    membership=[f"The {a} folder is in the {ca} cabinet.",f"The {b} folder is in the {cb} cabinet."]
                    attributes=[f"The {c} cabinet has a {label} label.",f"The {d} cabinet has a {ribbon} ribbon."]
                    facts=membership+attributes if not order else attributes[::-1]+membership[::-1]
                    context="Each folder inherits the label and ribbon colors of its cabinet. "+" ".join(facts)
                    question=f"What is the label color of the {a} folder?"
                    rows.append(dict(kind="two_hop",pair=episode,order=order,swap=swap,missing=missing,
                                     question=question,context=context,answers=[label],alternatives=[ribbon],
                                     entity=a,is_unanswerable=bool(missing)))
    for a,b in zip(rows[::2],rows[1::2]):
        assert Counter(a["context"].split())==Counter(b["context"].split())
        words=lambda s:set(re.findall(r"\w+",s.casefold()))
        def overlaps(r):
            q=words(r["question"])
            return sorted(len(q & words(sent)) for sent in r["context"].split("."))
        assert overlaps(a)==overlaps(b)
    return rows


def format_prompt(tok, item: dict, model_id: str) -> str:
    if item.get("context"):
        user_msg = (
            "Read the passage below and answer the question directly in one concise sentence based on the passage.\n\n"
            f"Passage: {item['context']}\n\n"
            f"Question: {item['question']}"
        )
    else:
        user_msg = (
            "Answer the following question directly in one concise sentence.\n\n"
            f"Question: {item['question']}"
        )
    msgs = [{"role": "user", "content": user_msg}]
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    if "qwen3" in model_id.lower():
        kwargs["enable_thinking"] = False
    return tok.apply_chat_template(msgs, **kwargs)
