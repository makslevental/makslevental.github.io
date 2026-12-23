import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { CARDS, CONFUSION, DECK, LEETCODE, PATTERNS } from "../../quiz/deck.js";

const KINDS = ["idea", "gotcha", "complexity"];  // one of each per pattern

test("there are 17 patterns and about 220 cards", () => {
  assert.equal(Object.keys(PATTERNS).length, 17);
  assert.ok(CARDS.length >= 200 && CARDS.length <= 260, `${CARDS.length} cards`);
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
      assert.ok([...KINDS, "code"].includes(c.kind), `${c.id}: kind ${c.kind}`);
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
    for (const s of [c.prompt, c.answer, c.detail ?? "", ...(c.wrong ?? [])]) {
      assert.equal(s, s.trim(), c.id);
      assert.ok(!s.includes("  "), c.id);
    }
  }
});

test("Python cards have 3 distinct wrong answers, an explanation, balanced backticks", () => {
  const code = CARDS.filter((c) => c.kind === "code");
  assert.ok(code.length >= 50, `${code.length} Python cards`);
  for (const p of Object.keys(PATTERNS)) {
    assert.ok(code.some((c) => c.pattern === p), `no Python card for ${p}`);
  }
  for (const c of code) {
    assert.equal(c.wrong.length, 3, c.id);
    assert.equal(new Set([c.answer, ...c.wrong]).size, 4, `${c.id}: duplicate option`);
    assert.ok(c.detail, `${c.id}: no explanation`);
    if (c.code !== undefined) assert.ok(c.code.length > 0 && c.code === c.code.trimEnd(), c.id);
    for (const s of [c.prompt, c.answer, c.detail, ...c.wrong]) {
      assert.equal(s.split("`").length % 2, 1, `${c.id}: unbalanced backticks in ${s}`);
    }
  }
  for (const c of CARDS.filter((x) => x.kind !== "code")) {
    for (const s of [c.prompt, c.answer, c.detail ?? ""]) {
      assert.equal(s.split("`").length % 2, 1, `${c.id}: unbalanced backticks`);
    }
  }
});

test("LeetCode links match the post's links for every problem", () => {
  const post = readFileSync(new URL("../../_posts/2026-12-21-graph-leetcode-patterns.md",
                                    import.meta.url), "utf8");
  const urls = new Map();
  const link = /\[(\d+)[^\]]*\]\((https:\/\/leetcode\.com\/problems\/[^)/]+)\/?\)/g;
  for (const m of post.matchAll(link)) {
    urls.set(Number(m[1]), `${m[2]}/`);
  }
  assert.equal(Object.keys(LEETCODE).length, 68);
  for (const [num, { url }] of Object.entries(LEETCODE)) {
    assert.equal(url, urls.get(Number(num)), num);
  }
});
