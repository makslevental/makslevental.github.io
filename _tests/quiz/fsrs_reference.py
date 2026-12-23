"""Replay random review sequences through py-fsrs and print each step's expected card as JSON.

usage: uv run --no-project --with fsrs==6.3.4 python -I fsrs_reference.py > cases.json
"""
import json
import random
import sys
from datetime import datetime, timedelta, timezone

from fsrs import Card, Rating, Scheduler

EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
DAY = 86_400_000


def to_ms(dt):
    return (dt - EPOCH) // timedelta(milliseconds=1)


def from_ms(ms):
    return EPOCH + timedelta(milliseconds=ms)


random.seed(0)
cases = []
for retention in (0.9, 0.8, 0.95):
    scheduler = Scheduler(desired_retention=retention, enable_fuzzing=False)
    for _ in range(200):
        t = 1_700_000_000_000 + random.randrange(10**9)
        card = Card(card_id=1, due=from_ms(t))
        steps = []
        for _ in range(random.randint(1, 25)):
            due = to_ms(card.due)
            # review on time, early, a little late, or much later
            offset = random.choice([0, -random.randrange(max(1, due - t)),
                                    random.randrange(3 * DAY), random.randrange(90 * DAY)])
            t = max(t + 1, due + offset)
            rating = random.choices([1, 2, 3, 4], weights=[2, 1, 6, 1])[0]
            card, _ = scheduler.review_card(card, Rating(rating), review_datetime=from_ms(t))
            steps.append({"time": t, "rating": rating, "state": int(card.state), "step": card.step,
                          "stability": card.stability, "difficulty": card.difficulty,
                          "due": to_ms(card.due)})
        cases.append({"retention": retention, "steps": steps})
json.dump(cases, sys.stdout)
