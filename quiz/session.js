// Session logic: which card to show next, today's counts, multiple-choice options, and
// duration formatting. Pure functions of (deck, data, settings, now).
import { State, retrievability } from "./fsrs.js";

const MINUTE = 60_000;
const HOUR = 3_600_000;
const DAY = 86_400_000;

export function startOfLocalDay(now) {
  const d = new Date(now);
  d.setHours(0, 0, 0, 0);
  return d.getTime();
}

const activeCards = (deck, settings) => deck.cards.filter((c) => settings.types.includes(c.type));

// Cards whose first-ever review happened today (local time).
export function newIntroducedToday(data, now) {
  const start = startOfLocalDay(now);
  const first = new Map();
  for (const e of data.log) {
    if (!first.has(e.id) || e.time < first.get(e.id)) first.set(e.id, e.time);
  }
  let n = 0;
  for (const t of first.values()) if (t >= start) n++;
  return n;
}

// { card, reason }: reason is "due", "new", "ahead" (keep studying), "wait" (only learning
// cards left; waitMs until the next one) or "done".
export function nextCard(deck, data, settings, now, { ahead = false, options } = {}) {
  const cards = activeCards(deck, settings);
  const state = (c) => data.cards[c.id];
  const seen = cards.filter(state);
  const unseen = cards.filter((c) => !state(c));
  const due = seen.filter((c) => state(c).due <= now).sort((a, b) => state(a).due - state(b).due);
  if (due.length) return { card: due[0], reason: "due" };
  const newLeft = settings.newPerDay - newIntroducedToday(data, now);
  if (newLeft > 0 && unseen.length) return { card: unseen[0], reason: "new" };
  if (ahead) {
    const weakest = seen
      .map((c) => ({ c, r: retrievability(state(c), now, options) }))
      .sort((x, y) => x.r - y.r)[0];
    if (weakest && (weakest.r < settings.retention || !unseen.length)) {
      return { card: weakest.c, reason: "ahead" };
    }
    if (unseen.length) return { card: unseen[0], reason: "ahead" };
  }
  const learning = seen.filter((c) => state(c).state !== State.Review);
  if (learning.length) {
    return { card: null, reason: "wait",
             waitMs: Math.min(...learning.map((c) => state(c).due)) - now };
  }
  return { card: null, reason: "done" };
}

export function summary(deck, data, settings, now) {
  const cards = activeCards(deck, settings);
  const state = (c) => data.cards[c.id];
  const seen = cards.filter(state);
  const today = data.log.filter((e) => e.time >= startOfLocalDay(now));
  const nextDue = Math.min(...seen.map((c) => state(c).due).filter((t) => t > now));
  const newLeft = Math.max(0, settings.newPerDay - newIntroducedToday(data, now));
  return {
    due: seen.filter((c) => state(c).due <= now).length,
    new: Math.min(newLeft, cards.length - seen.length),
    learning: seen.filter((c) => state(c).state !== State.Review && state(c).due > now).length,
    reviewedToday: today.length,
    accuracyToday: today.length ? today.filter((e) => e.grade > 1).length / today.length : null,
    seen: seen.length,
    total: cards.length,
    nextDue: Number.isFinite(nextDue) ? nextDue : null,
  };
}

export function shuffle(items, random) {
  const a = [...items];
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

// Up to 4 options: the right answer plus distractors (confusable patterns first), unique text.
export function choiceOptions(card, deck, random = Math.random) {
  if (card.wrong) {  // hand-written distractors
    const picked = [...new Set(card.wrong)].filter((t) => t !== card.answer).slice(0, 3);
    return shuffle([card.answer, ...picked], random)
      .map((text) => ({ text, correct: text === card.answer }));
  }
  const pool = card.type === "recognition"
    ? Object.entries(deck.patterns)
        .filter(([p]) => p !== card.pattern)
        .map(([pattern, text]) => ({ pattern, text }))
    : deck.cards
        .filter((c) => c.type === "recall" && c.kind === card.kind && c.pattern !== card.pattern)
        .map((c) => ({ pattern: c.pattern, text: c.answer }));
  const confusable = new Set(deck.confusion.filter((g) => g.includes(card.pattern)).flat());
  const near = shuffle(pool.filter((x) => confusable.has(x.pattern)), random);
  const far = shuffle(pool.filter((x) => !confusable.has(x.pattern)), random);
  const texts = new Set([card.answer]);
  const picked = [];
  for (const x of [...near.slice(0, 2), ...far, ...near.slice(2)]) {
    if (picked.length === 3) break;
    if (!texts.has(x.text)) {
      texts.add(x.text);
      picked.push(x.text);
    }
  }
  return shuffle([card.answer, ...picked], random)
    .map((text) => ({ text, correct: text === card.answer }));
}

export function formatDuration(ms) {
  if (ms < HOUR) return `${Math.max(1, Math.round(ms / MINUTE))}m`;
  if (ms < DAY) return `${Math.round(ms / HOUR)}h`;
  if (ms < 30 * DAY) return `${Math.round(ms / DAY)}d`;
  if (ms < 365 * DAY) return `${(ms / (30 * DAY)).toFixed(1)}mo`;
  return `${(ms / (365 * DAY)).toFixed(1)}y`;
}

// A brief explanation for a wrong multiple-choice pick: why the right answer fits, and what the
// picked answer is for instead. Built from the deck's own cards (key ideas and tells).
export function explainWrong(card, pickedText, deck) {
  if (card.wrong) return { why: null, whyNot: null };  // the card's own detail explains it
  const byId = (id) => deck.cards.find((c) => c.id === id);
  const name = (p) => deck.patterns[p];
  if (card.type === "recognition") {
    const picked = Object.keys(deck.patterns).find((p) => name(p) === pickedText);
    const idea = byId(`recall-${card.pattern}-idea`);
    const tell = picked && byId(`tell-${picked}-1`);
    return {
      why: idea ? `Why ${name(card.pattern)}: ${idea.answer}` : null,
      whyNot: tell ? `${name(picked)} is the tell for: ${tell.prompt}` : null,
    };
  }
  const owners = deck.cards
    .filter((c) => c.type === "recall" && c.kind === card.kind && c.answer === pickedText)
    .map((c) => name(c.pattern));
  return {
    why: null,
    whyNot: owners.length ? `What you picked is the ${card.kind} for ${owners.join(", ")}.` : null,
  };
}

// A short, human-readable review status for one card in the browse view.
export function cardStatus(state, reviews, now) {
  if (!state) return "New";
  const count = `${reviews} review${reviews === 1 ? "" : "s"}`;
  if (state.due <= now) return `Due now · ${count}`;
  const when = formatDuration(state.due - now);
  return state.state === State.Review ? `Due in ${when} · ${count}`
    : `Learning · due in ${when} · ${count}`;
}

// How a review of a card chosen from the browse list is logged: like the queue would serve it
// ("new" or "due"), or as studying ahead of schedule.
export function studyReason(state, now) {
  if (!state) return "new";
  return state.due <= now ? "due" : "ahead";
}

// Split text into plain strings and { num } references to known LeetCode problems, so they can
// be rendered as links. Numbers that are part of a size, power or decimal (200×200, 10^5, 0.9,
// 90,000) are left alone.
export function problemRefs(text, known) {
  const out = [];
  let last = 0;
  for (const m of text.matchAll(/(?<![\d×^.,])\b(\d{2,4})\b(?![\d×^,])/g)) {
    if (!(m[1] in known)) continue;
    if (m.index > last) out.push(text.slice(last, m.index));
    out.push({ num: Number(m[1]) });
    last = m.index + m[1].length;
  }
  if (last < text.length) out.push(text.slice(last));
  return out;
}
