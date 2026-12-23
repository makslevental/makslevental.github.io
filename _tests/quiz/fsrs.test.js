import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import {
  DEFAULT_OPTIONS, Rating, State, fuzzInterval, newCard, previewIntervals, retrievability,
  reviewCard, roundHalfEven,
} from "../../quiz/fsrs.js";

const MINUTE = 60_000;
const DAY = 86_400_000;
const T = Date.UTC(2026, 0, 1, 12);
const noFuzz = { ...DEFAULT_OPTIONS, fuzz: false };

test("roundHalfEven matches Python's round()", () => {
  for (const [x, r] of [[0.5, 0], [1.5, 2], [2.5, 2], [3.5, 4], [2.4, 2], [2.6, 3], [7, 7]]) {
    assert.equal(roundHalfEven(x), r, `round(${x})`);
  }
});

test("a new card's first Good review moves to the second learning step", () => {
  const c = reviewCard(newCard(T), Rating.Good, T, noFuzz);
  assert.equal(c.state, State.Learning);
  assert.equal(c.step, 1);
  assert.equal(c.due, T + 10 * MINUTE);
  assert.equal(c.lastReview, T);
});

test("Hard on a new card waits halfway between the first two learning steps", () => {
  const c = reviewCard(newCard(T), Rating.Hard, T, noFuzz);
  assert.equal(c.due, T + 5.5 * MINUTE);
});

test("Easy on a new card graduates it to review", () => {
  const c = reviewCard(newCard(T), Rating.Easy, T, noFuzz);
  assert.equal(c.state, State.Review);
  assert.equal(c.step, null);
  assert.ok(c.due - T >= DAY);
});

test("Again on a review card goes to relearning for 10 minutes", () => {
  const graduated = reviewCard(newCard(T), Rating.Easy, T, noFuzz);
  const later = graduated.due;
  const c = reviewCard(graduated, Rating.Again, later, noFuzz);
  assert.equal(c.state, State.Relearning);
  assert.equal(c.step, 0);
  assert.equal(c.due, later + 10 * MINUTE);
});

test("reviewCard does not mutate its input", () => {
  const card = newCard(T);
  const copy = { ...card };
  reviewCard(card, Rating.Good, T, noFuzz);
  assert.deepEqual(card, copy);
});

test("retrievability is the target after one stability's worth of days", () => {
  const card = { state: State.Review, step: null, stability: 10, difficulty: 5, due: T,
                 lastReview: T };
  assert.ok(Math.abs(retrievability(card, T + 10 * DAY) - 0.9) < 1e-12);
  assert.equal(retrievability(newCard(T), T), 0);
});

test("fuzzInterval stays within py-fsrs's fuzz range", () => {
  const lo = fuzzInterval(10 * DAY, { ...DEFAULT_OPTIONS, random: () => 0 });
  const hi = fuzzInterval(10 * DAY, { ...DEFAULT_OPTIONS, random: () => 0.9999999 });
  assert.equal(lo, 8 * DAY);
  assert.equal(hi, 12 * DAY);
  assert.equal(fuzzInterval(2 * DAY, DEFAULT_OPTIONS), 2 * DAY);  // under 2.5 days: unchanged
});

test("fuzzInterval matches py-fsrs's bounds in every fuzz range", () => {
  // [days, result with random() = 0, result with random() ≈ 1], from py-fsrs 6.3.4
  const cases = [[3, 2, 4], [5, 4, 6], [10, 8, 12], [25, 22, 28], [40, 36, 44],
                 [36500, 34673, 36500]];
  for (const [days, lo, hi] of cases) {
    assert.equal(fuzzInterval(days * DAY, { ...DEFAULT_OPTIONS, random: () => 0 }), lo * DAY);
    assert.equal(fuzzInterval(days * DAY, { ...DEFAULT_OPTIONS, random: () => 0.9999999 }),
                 hi * DAY);
  }
});

test("learning-step intervals are never fuzzed", () => {
  const c = reviewCard(newCard(T), Rating.Good, T, { ...DEFAULT_OPTIONS, random: () => 0 });
  assert.equal(c.due, T + 10 * MINUTE);
});

test("previewIntervals gives one interval per grade, increasing for a review card", () => {
  const card = reviewCard(newCard(T), Rating.Easy, T, noFuzz);
  const [again, hard, good, easy] = previewIntervals(card, card.due, DEFAULT_OPTIONS);
  assert.equal(again, 10 * MINUTE);
  assert.ok(hard <= good && good <= easy && again < hard);
});

test("matches py-fsrs on random review sequences", { skip: !process.env.FSRS_CASES }, () => {
  const cases = JSON.parse(readFileSync(process.env.FSRS_CASES, "utf8"));
  let checked = 0;
  for (const { retention, steps } of cases) {
    const options = { ...DEFAULT_OPTIONS, retention, fuzz: false };
    let card = newCard(steps[0].time);
    for (const s of steps) {
      card = reviewCard(card, s.rating, s.time, options);
      assert.equal(card.state, s.state);
      assert.equal(card.step, s.step);
      assert.equal(card.due, s.due);
      assert.ok(Math.abs(card.stability - s.stability) <= 1e-9 * Math.max(1, s.stability));
      assert.ok(Math.abs(card.difficulty - s.difficulty) <= 1e-9);
      checked++;
    }
  }
  assert.ok(checked > 1000, `only ${checked} reviews checked`);
});
