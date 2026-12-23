import assert from "node:assert/strict";
import { test } from "node:test";
import { CARDS, CONFUSION, DECK, PATTERNS } from "../../quiz/deck.js";

const KINDS = ["idea", "gotcha", "complexity"];

test("there are 17 patterns and about 150 cards", () => {
  assert.equal(Object.keys(PATTERNS).length, 17);
  assert.ok(CARDS.length >= 140 && CARDS.length <= 200, `${CARDS.length} cards`);
  assert.equal(DECK.cards, CARDS);
});

test("card ids are unique", () => {
  const ids = CARDS.map((c) => c.id);
  assert.equal(new Set(ids).size, ids.length);
});

test("every card is well formed", () => {
  for (const c of CARDS) {
    assert.ok(c.pattern in PATTERNS, `${c.id}: unknown pattern ${c.pattern}`);
    assert.ok(c.type === "recognition" || c.type === "recall", c.id);
    assert.ok(typeof c.prompt === "string" && c.prompt.length > 5, c.id);
    assert.ok(typeof c.answer === "string" && c.answer.length > 0, c.id);
    if (c.type === "recognition") {
      assert.equal(c.kind, undefined, c.id);
      assert.equal(c.answer, PATTERNS[c.pattern], c.id);
    } else {
      assert.ok(KINDS.includes(c.kind), `${c.id}: kind ${c.kind}`);
    }
  }
});

test("each pattern has one recall card of each kind and at least one recognition card", () => {
  for (const p of Object.keys(PATTERNS)) {
    for (const k of KINDS) {
      assert.equal(CARDS.filter((c) => c.pattern === p && c.kind === k).length, 1, `${p} ${k}`);
    }
    assert.ok(CARDS.some((c) => c.pattern === p && c.type === "recognition"), p);
  }
});

test("confusion groups only name real patterns", () => {
  for (const group of CONFUSION) {
    assert.ok(group.length >= 2);
    for (const p of group) assert.ok(p in PATTERNS, p);
  }
});

test("no line of text has trailing whitespace or a double space", () => {
  for (const c of CARDS) {
    for (const s of [c.prompt, c.answer, c.detail ?? ""]) {
      assert.equal(s, s.trim(), c.id);
      assert.ok(!s.includes("  "), c.id);
    }
  }
});
