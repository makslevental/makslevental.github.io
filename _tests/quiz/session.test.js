import assert from "node:assert/strict";
import { test } from "node:test";
import { DECK } from "../../quiz/deck.js";
import { DEFAULT_OPTIONS, State } from "../../quiz/fsrs.js";
import {
  choiceOptions, formatDuration, newIntroducedToday, nextCard, shuffle, startOfLocalDay, summary,
} from "../../quiz/session.js";
import { emptyData, recordReview } from "../../quiz/store.js";

const MINUTE = 60_000;
const HOUR = 3_600_000;
const DAY = 86_400_000;
const T = new Date(2026, 0, 10, 12).getTime();  // local noon
const options = { ...DEFAULT_OPTIONS, fuzz: false };
const settings = { mode: "choice", types: ["recognition", "recall"], newPerDay: 2, retention: 0.9 };

const deck = {
  patterns: { a: "Alpha", b: "Beta", c: "Gamma", d: "Delta", e: "Epsilon" },
  confusion: [["a", "b"]],
  cards: [
    { id: "r1", type: "recognition", pattern: "a", prompt: "p1", answer: "Alpha" },
    { id: "r2", type: "recognition", pattern: "b", prompt: "p2", answer: "Beta" },
    { id: "r3", type: "recognition", pattern: "c", prompt: "p3", answer: "Gamma" },
    { id: "k1", type: "recall", kind: "idea", pattern: "a", prompt: "q1", answer: "idea a" },
    { id: "k2", type: "recall", kind: "idea", pattern: "b", prompt: "q2", answer: "idea b" },
  ],
};

// A card reviewed with Easy (graduated to review), then due at `due`.
function withReviewCard(data, id, due) {
  const d = recordReview(data, id, 4, due - 3 * DAY, { mode: "flip", options });
  return { ...d, cards: { ...d.cards, [id]: { ...d.cards[id], due } } };
}

test("startOfLocalDay is local midnight", () => {
  const start = startOfLocalDay(T);
  assert.equal(new Date(start).getHours(), 0);
  assert.equal(T - start, 12 * HOUR);
  assert.equal(startOfLocalDay(start + DAY - 1), start);
});

test("due cards come first, most overdue first", () => {
  let data = withReviewCard(emptyData(), "r2", T - HOUR);
  data = withReviewCard(data, "r3", T - DAY);
  assert.equal(nextCard(deck, data, settings, T, { options }).card.id, "r3");
});

test("new cards are served in deck order up to the daily limit", () => {
  let data = emptyData();
  const first = nextCard(deck, data, settings, T, { options });
  assert.deepEqual([first.card.id, first.reason], ["r1", "new"]);
  data = recordReview(data, "r1", 4, T, { mode: "choice", options });
  data = recordReview(data, "r2", 4, T + MINUTE, { mode: "choice", options });
  assert.equal(newIntroducedToday(data, T + 2 * MINUTE), 2);
  const after = nextCard(deck, data, settings, T + 2 * MINUTE, { options });
  assert.equal(after.reason, "done");
  const tomorrow = nextCard(deck, data, settings, startOfLocalDay(T) + DAY + HOUR, { options });
  assert.equal(tomorrow.reason, "new");
});

test("cards in learning steps make the session wait for them", () => {
  let data = recordReview(emptyData(), "r1", 3, T, { mode: "choice", options });  // due in 10 min
  data = recordReview(data, "r2", 4, T, { mode: "choice", options });
  const next = nextCard(deck, data, settings, T + MINUTE, { options });
  assert.equal(next.reason, "wait");
  assert.equal(next.waitMs, 9 * MINUTE);
});

test("keep studying serves the weakest seen card, then new cards", () => {
  let data = withReviewCard(emptyData(), "r1", T + 30 * DAY);
  data = withReviewCard(data, "r2", T + 2 * DAY);
  data = { ...data, cards: { ...data.cards, r2: { ...data.cards.r2, lastReview: T - 60 * DAY } } };
  const full = { ...settings, newPerDay: 0 };
  assert.equal(nextCard(deck, data, full, T, { options }).reason, "done");
  const ahead = nextCard(deck, data, full, T, { ahead: true, options });
  assert.deepEqual([ahead.card.id, ahead.reason], ["r2", "ahead"]);
  const fresh = { ...data, cards: { r1: data.cards.r1 } };
  fresh.cards.r1 = { ...fresh.cards.r1, lastReview: T, stability: 100 };
  const learnNew = nextCard(deck, fresh, full, T, { ahead: true, options });
  assert.deepEqual([learnNew.card.id, learnNew.reason], ["r2", "ahead"]);
});

test("the card-type setting filters the queue", () => {
  const recallOnly = { ...settings, types: ["recall"] };
  assert.equal(nextCard(deck, emptyData(), recallOnly, T, { options }).card.id, "k1");
});

test("summary counts due, new, learning, today's reviews and the next due time", () => {
  let data = withReviewCard(emptyData(), "r3", T - HOUR);
  data = recordReview(data, "r1", 3, T - MINUTE, { mode: "choice", options });
  // Again waits 1 minute, so review it 30 s ago to keep it in learning (not due yet).
  data = recordReview(data, "r2", 1, T - 30_000, { mode: "choice", options });
  const s = summary(deck, data, settings, T);
  assert.equal(s.due, 1);
  assert.equal(s.new, 0);
  assert.equal(s.learning, 2);
  assert.equal(s.reviewedToday, 2);
  assert.equal(s.accuracyToday, 0.5);
  assert.equal(s.seen, 3);
  assert.equal(s.total, 5);
  assert.equal(data.cards.r1.state, State.Learning);
  assert.equal(s.nextDue, Math.min(data.cards.r1.due, data.cards.r2.due));
});

test("choice options always include the right answer once, with no duplicate text", () => {
  let random = 0.123;
  const rand = () => (random = (random * 9301 + 49297) % 233280 / 233280);
  for (const card of DECK.cards) {
    const opts = choiceOptions(card, DECK, rand);
    const texts = opts.map((o) => o.text);
    assert.equal(new Set(texts).size, texts.length, card.id);
    assert.equal(opts.filter((o) => o.correct).length, 1, card.id);
    assert.equal(opts.find((o) => o.correct).text, card.answer, card.id);
    assert.ok(opts.length >= 2 && opts.length <= 4, `${card.id}: ${opts.length}`);
  }
});

test("distractors come from the confusion map first", () => {
  const card = deck.cards[0];  // pattern a, confusable with b
  for (let seed = 0; seed < 20; seed++) {
    let x = seed / 20;
    const texts = choiceOptions(card, deck, () => (x = (x + 0.37) % 1)).map((o) => o.text);
    assert.ok(texts.includes("Beta"), texts.join(", "));
  }
  const recall = deck.cards[3];  // recall idea for a: the only other idea is b's
  const texts = choiceOptions(recall, deck).map((o) => o.text);
  assert.deepEqual([...texts].sort(), ["idea a", "idea b"]);
});

test("shuffle is a permutation", () => {
  assert.deepEqual(shuffle([1, 2, 3, 4, 5], Math.random).sort(), [1, 2, 3, 4, 5]);
});

test("formatDuration", () => {
  assert.equal(formatDuration(30_000), "1m");
  assert.equal(formatDuration(10 * MINUTE), "10m");
  assert.equal(formatDuration(5 * HOUR), "5h");
  assert.equal(formatDuration(3 * DAY), "3d");
  assert.equal(formatDuration(60 * DAY), "2.0mo");
  assert.equal(formatDuration(730 * DAY), "2.0y");
});

test("a learning card whose step has elapsed is due, not a wait", () => {
  const data = recordReview(emptyData(), "r1", 3, T, { mode: "choice", options });  // due T+10m
  const next = nextCard(deck, data, { ...settings, newPerDay: 0 }, T + 11 * MINUTE, { options });
  assert.deepEqual([next.card.id, next.reason], ["r1", "due"]);
});

test("keep studying prefers a new card while every seen card is still strong", () => {
  const data = recordReview(emptyData(), "r1", 4, T, { mode: "choice", options });
  const next = nextCard(deck, data, { ...settings, newPerDay: 0 }, T + HOUR,
                        { ahead: true, options });
  assert.deepEqual([next.card.id, next.reason], ["r2", "ahead"]);
});
