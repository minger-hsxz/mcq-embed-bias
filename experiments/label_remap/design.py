"""Deterministic development families and within-family prompt comparisons."""

from collections import Counter
from dataclasses import dataclass
import random
from typing import NamedTuple


LETTERS = "ABCD"
IDS = ("1", "2", "3", "4")
NAMES = ("Ada", "Ben", "Cara", "Dan", "Ella", "Finn", "Gina", "Hugo",
         "Iris", "Jack", "Kira", "Liam", "Maya", "Noah", "Omar", "Pia",
         "Rita", "Sam", "Tara", "Uma", "Vera", "Will", "Zoe")
CATEGORIES = ("arrival", "scores", "capacity", "membership")


@dataclass(frozen=True)
class Family:
    id: str
    category: str
    context: str
    questions: tuple
    options: tuple
    facts: tuple
    gold: tuple


class Condition(NamedTuple):
    semantic: int
    wording: int
    mapping: int
    order: int
    swap: int = -1


def make_families(per_category=30, seed=20261210):
    rng = random.Random(seed)
    families = []
    for category in CATEGORIES:
        for ix in range(per_category):
            names = tuple(rng.sample(NAMES, 4))
            facts = tuple(rng.sample(range(10, 90), 4))
            options = names
            if category == "arrival":
                context = f"The runners arrived in this order: {', '.join(names)}."
                questions = (("Who arrived first?", "Which runner was the earliest to arrive?"),
                             ("Who arrived last?", "Which runner was the latest to arrive?"))
                facts = tuple(range(4))
                gold = (facts.index(min(facts)), facts.index(max(facts)))
            elif category == "scores":
                context = "Quiz scores: " + ", ".join(
                    f"{name} earned {score} points" for name, score in zip(names, facts)
                ) + "."
                questions = (("Who had the highest score?", "Who earned the most points?"),
                             ("Who had the lowest score?", "Who earned the fewest points?"))
                gold = (facts.index(max(facts)), facts.index(min(facts)))
            elif category == "capacity":
                names = tuple(f"Room {name}" for name in names)
                options = names
                context = "Seating capacity: " + ", ".join(
                    f"{name} seats {size}" for name, size in zip(names, facts)
                ) + "."
                ranks = [sorted(facts).index(size) for size in facts]
                questions = (("Which room has the second-largest capacity?",
                              "Which room seats more people than exactly two other rooms?"),
                             ("Which room has the second-smallest capacity?",
                              "Which room seats fewer people than exactly two other rooms?"))
                gold = (ranks.index(2), ranks.index(1))
            else:
                alpha, beta = rng.sample(("art", "chess", "dance", "film", "music", "robotics"), 2)
                facts = (alpha, beta, "both", "neither")
                context = (f"{names[0]} joined only the {alpha} club. {names[1]} joined only "
                           f"the {beta} club. {names[2]} joined both clubs. "
                           f"{names[3]} joined neither club.")
                questions = ((f"Who joined the {alpha} club but not the {beta} club?",
                              f"Who belongs to the {alpha} club and does not belong to the {beta} club?"),
                             (f"Who joined the {beta} club but not the {alpha} club?",
                              f"Who belongs to the {beta} club and does not belong to the {alpha} club?"))
                gold = (facts.index(alpha), facts.index(beta))
            perm = rng.sample(range(4), 4)
            families.append(Family(
                f"{category}-{ix:02d}", category, context, questions,
                tuple(options[i] for i in perm), tuple(facts[i] for i in perm),
                tuple(perm.index(i) for i in gold),
            ))
    return families


def rotate(items, offset):
    return items[offset:] + items[:offset]


def swaps(family):
    distractors = [idx for idx in range(4) if idx not in family.gold]
    return tuple(zip(family.gold, distractors))


def mapping_for(family, condition):
    labels = list(rotate(LETTERS, condition.mapping))
    if condition.swap >= 0:
        a, b = swaps(family)[condition.swap]
        labels[a], labels[b] = labels[b], labels[a]
    return labels


def render(family, condition, prompt_style):
    labels = mapping_for(family, condition)
    question = family.questions[condition.semantic][condition.wording]
    option_order = rotate(tuple(range(4)), condition.order)
    if prompt_style == "mapping":
        instruction = "Choose the correct option. Use the answer key to give its letter."
        options = [f"{IDS[i]}. {family.options[i]}" for i in option_order]
        key = ["Answer key: " + ", ".join(f"{IDS[i]}={labels[i]}" for i in range(4))]
    else:
        instruction = "Choose the correct option. Give its letter."
        options = [f"{labels[i]}. {family.options[i]}" for i in option_order]
        key = []
    lines = [instruction, family.context, f"Question: {question}", *options, *key, "Answer:"]
    return "\n".join(lines), labels[family.gold[condition.semantic]]


def comparisons(family, scope, balanced_wording=False):
    for semantic in range(2):
        other = 1 - semantic
        shift_to_match = (family.gold[semantic] - family.gold[other]) % 4
        for wording in range(2):
            for mapping in range(4):
                orders = (0,) if scope == "smoke" else range(4)
                for order in orders:
                    anchor = Condition(semantic, wording, mapping, order)
                    # Both targets of the primary ranking change the mapping.
                    positive = Condition(semantic, 1 - wording, (mapping + shift_to_match) % 4, order)
                    negative_wording = 1 - wording if balanced_wording else wording
                    negative = Condition(other, negative_wording, positive.mapping, order)
                    yield "ranking", anchor, positive, negative
                    positive_same = Condition(semantic, 1 - wording, mapping, order)
                    negative_diff = Condition(other, negative_wording, mapping, order)
                    yield "ranking_no_remap", anchor, positive_same, negative_diff
                    if order == 0:
                        yield ("swap", anchor, anchor._replace(swap=semantic),
                               anchor._replace(swap=other))
                    if scope == "full":
                        yield "position", anchor, anchor._replace(order=(order + 1) % 4), None


def validated_prompts(family, scope, prompt_style, balanced_wording=False):
    assert len(set(family.options)) == 4 and family.gold[0] != family.gold[1]
    contrasts = list(comparisons(family, scope, balanced_wording))
    conditions = sorted({c for _, *pair in contrasts for c in pair if c is not None})
    prompts = {c: render(family, c, prompt_style) for c in conditions}
    labels_by_text = {}
    for text, label in prompts.values():
        assert labels_by_text.setdefault(text, label) == label
    base = [c for c in conditions if c.swap < 0]
    assert set(Counter(prompts[c][1] for c in base).values()) == {len(base) // 4}
    for kind, anchor, target, control in contrasts:
        label = prompts[anchor][1]
        if kind in ("swap", "ranking"):
            assert prompts[target][1] != label == prompts[control][1]
        elif kind == "ranking_no_remap":
            assert prompts[target][1] == label != prompts[control][1]
        elif kind == "position":
            assert prompts[target][1] == label
        if kind == "swap":
            base_map = mapping_for(family, anchor)
            for variant in (target, control):
                new_map = mapping_for(family, variant)
                assert sum(x != y for x, y in zip(base_map, new_map)) == 2
                assert variant[:4] == anchor[:4]
    return prompts, contrasts
