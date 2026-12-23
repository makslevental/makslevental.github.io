// Persistence for the quiz: one versioned localStorage entry holding per-card FSRS state, an
// append-only review log, and settings. Everything except load/save is pure.
import { DEFAULT_OPTIONS, newCard, reviewCard } from "./fsrs.js";

export const KEY = "graph-quiz/v1";
export const DEFAULT_SETTINGS = { mode: "choice", types: ["recognition", "recall"], newPerDay: 15,
                                  retention: 0.9 };

export function emptyData() {
  return { version: 1, cards: {}, log: [],
           settings: { ...DEFAULT_SETTINGS, types: [...DEFAULT_SETTINGS.types] } };
}

export function fsrsOptions(settings) {
  return { ...DEFAULT_OPTIONS, retention: settings.retention };
}

function isValid(d) {
  return !!d && typeof d === "object" && d.version === 1
    && !!d.cards && typeof d.cards === "object" && !Array.isArray(d.cards)
    && Array.isArray(d.log)
    && d.log.every((e) => !!e && typeof e.id === "string" && [1, 2, 3, 4].includes(e.grade)
                          && Number.isFinite(e.time))
    && !!d.settings && typeof d.settings === "object" && !Array.isArray(d.settings);
}

const MODES = ["choice", "flip"];
const TYPES = ["recognition", "recall"];

// A complete settings object; any bad field falls back to its default.
export function sanitizeSettings(s) {
  const src = s && typeof s === "object" && !Array.isArray(s) ? s : {};
  const types = Array.isArray(src.types) && src.types.length > 0
    && src.types.every((t) => TYPES.includes(t)) ? [...new Set(src.types)]
    : [...DEFAULT_SETTINGS.types];
  const { newPerDay, retention } = src;
  return {
    mode: MODES.includes(src.mode) ? src.mode : DEFAULT_SETTINGS.mode,
    types,
    newPerDay: Number.isInteger(newPerDay) && newPerDay >= 0 && newPerDay <= 500
      ? newPerDay : DEFAULT_SETTINGS.newPerDay,
    retention: Number.isFinite(retention) && retention >= 0.7 && retention <= 0.99
      ? retention : DEFAULT_SETTINGS.retention,
  };
}

const nullOrFinite = (v) => v === null || Number.isFinite(v);

function isValidCard(c) {
  return !!c && typeof c === "object" && Number.isFinite(c.due) && [1, 2, 3].includes(c.state)
    && nullOrFinite(c.stability) && nullOrFinite(c.difficulty) && nullOrFinite(c.lastReview);
}

function normalize(d) {
  const settings = sanitizeSettings(d.settings);
  const cards = Object.values(d.cards).every(isValidCard)
    ? d.cards : replay(d.log, fsrsOptions(settings));
  return { ...d, cards, settings };
}

export function load(storage) {
  let raw = null;
  try {
    raw = storage.getItem(KEY);
  } catch {
    return { data: emptyData(), recovered: false };
  }
  if (raw == null) return { data: emptyData(), recovered: false };
  try {
    const d = JSON.parse(raw);
    if (isValid(d)) return { data: normalize(d), recovered: false };
  } catch {
    // fall through: keep a backup and start fresh
  }
  try {
    storage.setItem(`${KEY}/backup-${Date.now()}`, raw);
    storage.setItem(KEY, JSON.stringify(emptyData()));
  } catch {
    // best effort
  }
  return { data: emptyData(), recovered: true };
}

export function save(storage, data) {
  try {
    storage.setItem(KEY, JSON.stringify(data));
    return true;
  } catch {
    return false;
  }
}

export function recordReview(data, id, grade, now, { mode, ahead = false, options }) {
  const card = reviewCard(data.cards[id] ?? newCard(now), grade, now, options);
  return { ...data, cards: { ...data.cards, [id]: card },
           log: [...data.log, { id, grade, time: now, mode, ahead }] };
}

// Rebuild every card's state from a time-ordered log, without fuzzing (deterministic).
export function replay(log, options) {
  const noFuzz = { ...options, fuzz: false };
  const cards = {};
  for (const e of log) {
    cards[e.id] = reviewCard(cards[e.id] ?? newCard(e.time), e.grade, e.time, noFuzz);
  }
  return cards;
}

const cmp = (x, y) => (x < y ? -1 : x > y ? 1 : 0);
const byTime = (a, b) => a.time - b.time || cmp(a.id, b.id) || a.grade - b.grade
  || cmp(String(a.mode), String(b.mode)) || cmp(Boolean(a.ahead), Boolean(b.ahead));

// Union of both devices' reviews (sorted, then deduplicated by id, time and grade), replayed.
// Settings are kept from `current`.
export function mergeData(current, other, options) {
  const seen = new Set();
  const log = [];
  for (const e of [...current.log, ...other.log].sort(byTime)) {
    const key = `${e.id}|${e.time}|${e.grade}`;
    if (!seen.has(key)) {
      seen.add(key);
      log.push(e);
    }
  }
  return { version: 1, cards: replay(log, options), log,
           settings: { ...current.settings, types: [...current.settings.types] } };
}

export function exportJSON(data) {
  return JSON.stringify(data, null, 2);
}

export function parseImport(text) {
  let d;
  try {
    d = JSON.parse(text);
  } catch {
    throw new Error("That file isn't valid JSON.");
  }
  if (!isValid(d)) throw new Error("That file isn't a graph-quiz progress export.");
  return d;
}
