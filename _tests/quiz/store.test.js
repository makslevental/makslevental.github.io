import assert from "node:assert/strict";
import { test } from "node:test";
import { DEFAULT_OPTIONS } from "../../quiz/fsrs.js";
import {
  DEFAULT_SETTINGS, KEY, emptyData, exportJSON, fsrsOptions, load, mergeData, parseImport,
  recordReview, replay, sanitizeSettings, save,
} from "../../quiz/store.js";

const T = Date.UTC(2026, 0, 1, 12);
const DAY = 86_400_000;
const options = { ...DEFAULT_OPTIONS, fuzz: false };

function memoryStorage(failWrites = false) {
  const m = new Map();
  return {
    getItem: (k) => (m.has(k) ? m.get(k) : null),
    setItem: (k, v) => {
      if (failWrites) throw new Error("QuotaExceededError");
      m.set(k, String(v));
    },
    keys: () => [...m.keys()],
  };
}

function mulberry32(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// A device's history: `count` random reviews of the given card ids starting at `start`.
function simulate(seed, ids, count, start) {
  const rand = mulberry32(seed);
  let data = emptyData();
  let t = start;
  for (let i = 0; i < count; i++) {
    t += Math.floor(rand() * 3 * DAY);
    const id = ids[Math.floor(rand() * ids.length)];
    data = recordReview(data, id, 1 + Math.floor(rand() * 4), t, { mode: "flip", options });
  }
  return data;
}

test("save then load round-trips", () => {
  const storage = memoryStorage();
  const data = recordReview(emptyData(), "a", 3, T, { mode: "choice", options });
  assert.equal(save(storage, data), true);
  const { data: loaded, recovered } = load(storage);
  assert.equal(recovered, false);
  assert.deepEqual(loaded, data);
});

test("load with nothing stored gives empty data with default settings", () => {
  const { data, recovered } = load(memoryStorage());
  assert.equal(recovered, false);
  assert.deepEqual(data, emptyData());
  assert.deepEqual(data.settings, DEFAULT_SETTINGS);
});

test("load fills in settings fields missing from older saves", () => {
  const storage = memoryStorage();
  const old = { version: 1, cards: {}, log: [], settings: { mode: "flip" } };
  storage.setItem(KEY, JSON.stringify(old));
  const { data } = load(storage);
  assert.equal(data.settings.mode, "flip");
  assert.equal(data.settings.newPerDay, DEFAULT_SETTINGS.newPerDay);
});

test("unreadable stored data starts fresh and keeps a backup", () => {
  const storage = memoryStorage();
  storage.setItem(KEY, "{not json");
  const { data, recovered } = load(storage);
  assert.equal(recovered, true);
  assert.deepEqual(data, emptyData());
  const backups = storage.keys().filter((k) => k.startsWith(`${KEY}/backup-`));
  assert.equal(backups.length, 1);
  assert.equal(storage.getItem(backups[0]), "{not json");
});

test("save reports failure instead of throwing", () => {
  assert.equal(save(memoryStorage(true), emptyData()), false);
});

test("recordReview appends to the log and updates the card without mutating", () => {
  const before = emptyData();
  const after = recordReview(before, "x", 3, T, { mode: "choice", ahead: true, options });
  assert.deepEqual(before, emptyData());
  assert.deepEqual(after.log, [{ id: "x", grade: 3, time: T, mode: "choice", ahead: true }]);
  assert.equal(after.cards.x.lastReview, T);
});

test("replay of a log reproduces unfuzzed live reviews exactly", () => {
  const data = simulate(1, ["a", "b", "c"], 40, T);
  assert.deepEqual(replay(data.log, options), data.cards);
});

test("merge is commutative and idempotent", () => {
  const a = simulate(2, ["a", "b", "c", "d"], 30, T);
  const b = simulate(3, ["b", "c", "e"], 30, T + DAY / 2);
  const ab = mergeData(a, b, options);
  const ba = mergeData(b, a, options);
  assert.deepEqual(ab.cards, ba.cards);
  assert.deepEqual(ab.log, ba.log);
  const again = mergeData(ab, b, options);
  assert.deepEqual(again.cards, ab.cards);
  assert.deepEqual(again.log, ab.log);
  assert.equal(ab.log.length, a.log.length + b.log.length);
  assert.deepEqual(ab.settings, a.settings);
});

test("merge keeps every review exactly once and in time order", () => {
  const a = simulate(4, ["a", "b"], 20, T);
  const merged = mergeData(a, a, options);
  assert.equal(merged.log.length, a.log.length);
  for (let i = 1; i < merged.log.length; i++) {
    assert.ok(merged.log[i - 1].time <= merged.log[i].time);
  }
});

test("export then import round-trips; junk is rejected", () => {
  const data = simulate(5, ["a"], 5, T);
  assert.deepEqual(parseImport(exportJSON(data)), data);
  assert.throws(() => parseImport("nope"), /valid JSON/);
  assert.throws(() => parseImport(JSON.stringify({ version: 2 })), /progress export/);
  const badLog = JSON.stringify({ ...data, log: [{ id: 1 }] });
  assert.throws(() => parseImport(badLog), /progress export/);
});

test("fsrsOptions applies the target retention", () => {
  assert.equal(fsrsOptions({ ...DEFAULT_SETTINGS, retention: 0.85 }).retention, 0.85);
});

test("load sanitizes bad settings fields and keeps valid ones", () => {
  const storage = memoryStorage();
  const bad = { mode: "flip", types: null, newPerDay: 7, retention: "abc" };
  storage.setItem(KEY, JSON.stringify({ version: 1, cards: {}, log: [], settings: bad }));
  const { data, recovered } = load(storage);
  assert.equal(recovered, false);
  assert.deepEqual(data.settings, { ...DEFAULT_SETTINGS, mode: "flip", newPerDay: 7 });
});

test("sanitizeSettings checks every field", () => {
  const s = sanitizeSettings({ mode: "x", types: ["recall", "recall"], newPerDay: 1.5,
                               retention: 1 });
  assert.deepEqual(s, { ...DEFAULT_SETTINGS, types: ["recall"] });
  assert.deepEqual(sanitizeSettings({ types: [] }).types, DEFAULT_SETTINGS.types);
  assert.deepEqual(sanitizeSettings({ types: ["recall", "nope"] }).types, DEFAULT_SETTINGS.types);
  assert.notEqual(sanitizeSettings({}).types, DEFAULT_SETTINGS.types);
  assert.equal(sanitizeSettings({ newPerDay: 501 }).newPerDay, DEFAULT_SETTINGS.newPerDay);
  assert.equal(sanitizeSettings({ newPerDay: 0 }).newPerDay, 0);
  assert.equal(sanitizeSettings({ retention: 0.69 }).retention, DEFAULT_SETTINGS.retention);
});

test("load replays the log when a stored card is invalid", () => {
  const good = simulate(6, ["a"], 6, T);
  const storage = memoryStorage();
  storage.setItem(KEY, JSON.stringify({ ...good, cards: { a: 5 } }));
  const { data, recovered } = load(storage);
  assert.equal(recovered, false);
  assert.deepEqual(data.cards, good.cards);
});

test("load treats array settings as unreadable", () => {
  const storage = memoryStorage();
  const raw = JSON.stringify({ version: 1, cards: {}, log: [], settings: [] });
  storage.setItem(KEY, raw);
  const { data, recovered } = load(storage);
  assert.equal(recovered, true);
  assert.deepEqual(data, emptyData());
  assert.equal(storage.keys().filter((k) => k.startsWith(`${KEY}/backup-`)).length, 1);
});

test("repeated loads of corrupt data keep exactly one backup", () => {
  const storage = memoryStorage();
  storage.setItem(KEY, "{not json");
  load(storage);
  const second = load(storage);
  assert.equal(second.recovered, false);
  assert.equal(storage.keys().filter((k) => k.startsWith(`${KEY}/backup-`)).length, 1);
});

test("merge of devices sharing a history prefix", () => {
  const base = simulate(7, ["a", "b", "c"], 15, T);
  const extend = (data, seed, start) => {
    const rand = mulberry32(seed);
    let d = data;
    let t = start;
    for (let i = 0; i < 10; i++) {
      t += Math.floor(rand() * 2 * DAY) + 1;
      const id = ["a", "b", "d"][Math.floor(rand() * 3)];
      d = recordReview(d, id, 1 + Math.floor(rand() * 4), t, { mode: "flip", options });
    }
    return d;
  };
  const end = base.log[base.log.length - 1].time;
  const a = extend(base, 8, end);
  const b = extend(base, 9, end + 1000);
  const ab = mergeData(a, b, options);
  const ba = mergeData(b, a, options);
  assert.equal(ab.log.length, base.log.length + 10 + 10);
  assert.deepEqual(ab, ba);
  assert.deepEqual(mergeData(ab, b, options), ab);
  assert.deepEqual(ab.cards, replay(ab.log, options));
  const onBoth = ["a", "b"].find((id) => (
    a.log.slice(base.log.length).some((e) => e.id === id)
    && b.log.slice(base.log.length).some((e) => e.id === id)));
  assert.ok(onBoth);
  assert.notDeepEqual(ab.cards[onBoth], a.cards[onBoth]);
});

test("merge is order-independent for time ties and duplicates differing in mode", () => {
  const e = (id, mode, ahead = false) => ({ id, grade: 3, time: T, mode, ahead });
  const mk = (log) => ({ ...emptyData(), log });
  const a = mk([e("x", "flip"), e("y", "flip")]);
  const b = mk([e("y", "choice"), e("x", "flip", true)]);
  const ab = mergeData(a, b, options);
  const ba = mergeData(b, a, options);
  assert.deepEqual(ab, ba);
  assert.equal(ab.log.length, 2);
  assert.deepEqual(ab.log.map((x) => x.id), ["x", "y"]);
});

test("mergeData does not mutate its inputs", () => {
  const a = simulate(10, ["a", "b"], 10, T);
  const b = simulate(11, ["b", "c"], 10, T);
  const [ac, bc] = [structuredClone(a), structuredClone(b)];
  const merged = mergeData(a, b, options);
  assert.deepEqual(a, ac);
  assert.deepEqual(b, bc);
  assert.notEqual(merged.settings.types, a.settings.types);
});
