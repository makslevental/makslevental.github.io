// FSRS-6 scheduler, ported from py-fsrs v6.3.4 (fsrs/scheduler.py), default parameters.
// Times are epoch milliseconds. Every function is pure: cards are plain objects
// { state, step, stability, difficulty, due, lastReview } and are never mutated.

export const DEFAULT_PARAMETERS = [
  0.212, 1.2931, 2.3065, 8.2956, 6.4133, 0.8334, 3.0194, 0.001, 1.8722, 0.1666, 0.796,
  1.4835, 0.0614, 0.2629, 1.6483, 0.6014, 1.8729, 0.5425, 0.0912, 0.0658, 0.1542,
];
export const State = { Learning: 1, Review: 2, Relearning: 3 };
export const Rating = { Again: 1, Hard: 2, Good: 3, Easy: 4 };

const MINUTE = 60_000;
const DAY = 86_400_000;
const STABILITY_MIN = 0.001;
const FUZZ_RANGES = [
  { start: 2.5, end: 7, factor: 0.15 },
  { start: 7, end: 20, factor: 0.1 },
  { start: 20, end: Infinity, factor: 0.05 },
];

export const DEFAULT_OPTIONS = {
  parameters: DEFAULT_PARAMETERS,
  retention: 0.9,
  learningSteps: [1 * MINUTE, 10 * MINUTE],
  relearningSteps: [10 * MINUTE],
  maximumInterval: 36500,
  fuzz: true,
  random: Math.random,
};

// Python's round(): exact halves go to the even neighbour (Math.round rounds them up).
export function roundHalfEven(x) {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

export function newCard(now) {
  return { state: State.Learning, step: 0, stability: null, difficulty: null, due: now,
           lastReview: null };
}

const clampDifficulty = (d) => Math.min(Math.max(d, 1), 10);
const clampStability = (s) => Math.max(s, STABILITY_MIN);
const elapsedDays = (later, earlier) => Math.floor((later - earlier) / DAY);  // timedelta.days

function decayAndFactor(o) {
  const decay = -o.parameters[20];
  return { decay, factor: 0.9 ** (1 / decay) - 1 };
}

export function retrievability(card, now, o = DEFAULT_OPTIONS) {
  if (card.lastReview == null || card.stability == null) return 0;
  const { decay, factor } = decayAndFactor(o);
  const t = Math.max(0, elapsedDays(now, card.lastReview));
  return (1 + factor * t / card.stability) ** decay;
}

function initialStability(rating, o) {
  return clampStability(o.parameters[rating - 1]);
}

function initialDifficulty(rating, o) {
  const w = o.parameters;
  return w[4] - Math.E ** (w[5] * (rating - 1)) + 1;
}

function nextIntervalDays(stability, o) {
  const { decay, factor } = decayAndFactor(o);
  const days = roundHalfEven((stability / factor) * (o.retention ** (1 / decay) - 1));
  return Math.min(Math.max(days, 1), o.maximumInterval);
}

function shortTermStability(stability, rating, o) {
  const w = o.parameters;
  let increase = Math.E ** (w[17] * (rating - 3 + w[18])) * stability ** -w[19];
  if (rating !== Rating.Again) increase = Math.max(increase, 1);
  return clampStability(stability * increase);
}

function nextDifficulty(difficulty, rating, o) {
  const w = o.parameters;
  const delta = -(w[6] * (rating - 3));
  const damped = difficulty + (10 - difficulty) * delta / 9;
  return clampDifficulty(w[7] * initialDifficulty(Rating.Easy, o) + (1 - w[7]) * damped);
}

function nextStability(difficulty, stability, r, rating, o) {
  const w = o.parameters;
  let s;
  if (rating === Rating.Again) {
    const longTerm = w[11] * difficulty ** -w[12] * ((stability + 1) ** w[13] - 1)
      * Math.E ** ((1 - r) * w[14]);
    const shortTerm = stability / Math.E ** (w[17] * w[18]);
    s = Math.min(longTerm, shortTerm);
  } else {
    const hardPenalty = rating === Rating.Hard ? w[15] : 1;
    const easyBonus = rating === Rating.Easy ? w[16] : 1;
    s = stability * (1 + Math.E ** w[8] * (11 - difficulty) * stability ** -w[9]
      * (Math.E ** ((1 - r) * w[10]) - 1) * hardPenalty * easyBonus);
  }
  return clampStability(s);
}

export function fuzzInterval(intervalMs, o) {
  const days = Math.floor(intervalMs / DAY);
  if (days < 2.5) return intervalMs;
  let delta = 1;
  for (const r of FUZZ_RANGES) delta += r.factor * Math.max(Math.min(days, r.end) - r.start, 0);
  let lo = roundHalfEven(days - delta);
  let hi = roundHalfEven(days + delta);
  lo = Math.max(2, lo);
  hi = Math.min(hi, o.maximumInterval);
  lo = Math.min(lo, hi);
  return Math.min(Math.floor(o.random() * (hi - lo + 1) + lo), o.maximumInterval) * DAY;
}

export function reviewCard(card, rating, now, o = DEFAULT_OPTIONS) {
  const c = { ...card };
  const days = c.lastReview == null ? null : elapsedDays(now, c.lastReview);
  const sameDay = days !== null && days < 1;
  const updateMemory = () => {
    c.stability = sameDay
      ? shortTermStability(c.stability, rating, o)
      : nextStability(c.difficulty, c.stability, retrievability(c, now, o), rating, o);
    c.difficulty = nextDifficulty(c.difficulty, rating, o);
  };
  const graduate = () => {
    c.state = State.Review;
    c.step = null;
    return nextIntervalDays(c.stability, o) * DAY;
  };

  let interval;
  if (c.state === State.Review) {
    updateMemory();
    if (rating === Rating.Again && o.relearningSteps.length > 0) {
      c.state = State.Relearning;
      c.step = 0;
      interval = o.relearningSteps[0];
    } else {
      interval = nextIntervalDays(c.stability, o) * DAY;
    }
  } else {  // Learning or Relearning
    const steps = c.state === State.Learning ? o.learningSteps : o.relearningSteps;
    if (c.state === State.Learning && (c.stability == null || c.difficulty == null)) {
      c.stability = initialStability(rating, o);
      c.difficulty = clampDifficulty(initialDifficulty(rating, o));
    } else {
      updateMemory();
    }
    if (steps.length === 0 || (c.step >= steps.length && rating !== Rating.Again)) {
      interval = graduate();
    } else if (rating === Rating.Again) {
      c.step = 0;
      interval = steps[0];
    } else if (rating === Rating.Hard) {
      if (c.step === 0) interval = steps.length === 1 ? steps[0] * 1.5 : (steps[0] + steps[1]) / 2;
      else interval = steps[c.step];
    } else if (rating === Rating.Good) {
      if (c.step + 1 === steps.length) {
        interval = graduate();
      } else {
        c.step += 1;
        interval = steps[c.step];
      }
    } else {
      interval = graduate();
    }
  }
  if (o.fuzz && c.state === State.Review) interval = fuzzInterval(interval, o);
  c.due = now + interval;
  c.lastReview = now;
  return c;
}

// The interval each grade (Again, Hard, Good, Easy) would give right now, without fuzzing.
export function previewIntervals(card, now, o = DEFAULT_OPTIONS) {
  const noFuzz = { ...o, fuzz: false };
  return [1, 2, 3, 4].map((rating) => reviewCard(card, rating, now, noFuzz).due - now);
}
