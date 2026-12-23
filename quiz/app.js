// The quiz UI. All scheduling and bookkeeping lives in the pure modules; this file only
// renders screens and turns clicks and key presses into reviews.
import { DECK } from "./deck.js";
import { newCard, previewIntervals } from "./fsrs.js";
import {
  cardStatus, choiceOptions, explainWrong, formatDuration, nextCard, problemRefs, startOfLocalDay,
  studyReason, summary,
} from "./session.js";
import {
  emptyData, exportJSON, fsrsOptions, load, mergeData, parseImport, recordReview,
  sanitizeSettings, save,
} from "./store.js";

const POST = "../graph-leetcode-patterns/";
const KIND_LABEL = { idea: "Key idea", gotcha: "Gotcha", complexity: "Complexity",
                     code: "Python" };
const GRADES = ["Again", "Hard", "Good", "Easy"];
const $ = (selector) => document.querySelector(selector);
const main = $("#main");
const dialog = $("#settings");
const form = $("#settings-form");

let { data, recovered } = load(localStorage);
let ahead = false;       // "Keep studying" was pressed
let timer = null;        // re-render when the next learning card is due
let keyHandler = null;   // keyboard handling for the current screen
let screen = "card";     // "card", "summary" or "browse"
// The browse list's state, kept so returning from a card lands where you left off.
const browseView = { query: "", open: new Set(), answers: false, focus: null };
let aheadDay = 0;        // local day on which "Keep studying" was pressed
let cardShownAt = 0;     // when the current card was rendered (double-tap guard)
let forceRender = false; // the settings dialog closed after a change other than settings

const TAP_GUARD_MS = 400;
// Wraps a click handler so a stray second tap on a just-rendered card is ignored.
const guarded = (fn) => () => { if (Date.now() - cardShownAt >= TAP_GUARD_MS) fn(); };

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "class") node.className = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value);
  }
  for (const child of children) if (child != null) node.append(child);
  return node;
}

function toast(message) {
  const t = $("#toast");
  t.textContent = message;
  showToast();
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => t.hidePopover(), 4000);
}

// Popovers join the top layer in the order they open, so re-show to land above a modal.
function showToast() {
  const t = $("#toast");
  if (t.matches(":popover-open")) t.hidePopover();
  t.showPopover();
}

function persist() {
  if (!save(localStorage, data)) {
    toast("Couldn't save progress: browser storage is full or unavailable.");
  }
}

function updateCounts(now) {
  const s = summary(DECK, data, data.settings, now);
  $("#counts").textContent = `${s.due} due · ${s.new} new · ${s.learning} learning`;
  return s;
}

function render() {
  $("#browse").textContent = "Cards";
  clearTimeout(timer);
  keyHandler = null;
  const now = Date.now();
  const s = updateCounts(now);
  const next = nextCard(DECK, data, data.settings, now,
                        { ahead, options: fsrsOptions(data.settings) });
  if (next.reason === "wait" || next.reason === "done") showSummary(s, next, now);
  else showCard(next);
}

function answer(card, grade, reason) {
  data = recordReview(data, card.id, grade, Date.now(), {
    mode: data.settings.mode, ahead: reason === "ahead", options: fsrsOptions(data.settings),
  });
  persist();
}

// Card text with `backticks` rendered as inline code and LeetCode problem numbers as links
// labelled with the problem's title (built from text nodes, never HTML). Pass links: false
// inside buttons.
function rich(text, { links = true } = {}) {
  return text.split("`").flatMap((part, i) => {
    if (i % 2) return [el("code", {}, part)];
    return problemRefs(part, DECK.leetcode).map((p) => (typeof p === "string" ? p
      : !links ? DECK.leetcode[p.num].title
      : el("a", { href: DECK.leetcode[p.num].url, target: "_blank", rel: "noopener",
                  title: `LeetCode ${p.num}` }, DECK.leetcode[p.num].title)));
  });
}

function snippet(code) {
  return code ? el("pre", { class: "snippet" }, el("code", {}, code)) : null;
}

function reveal(card, explanation = null) {
  return el("div", { class: "reveal" },
    el("p", { class: "answer" }, ...rich(card.answer)),
    explanation?.why ? el("p", { class: "explain" }, ...rich(explanation.why)) : null,
    explanation?.whyNot ? el("p", { class: "explain" }, ...rich(explanation.whyNot)) : null,
    card.detail ? el("p", { class: "detail" }, ...rich(card.detail)) : null,
    el("p", { class: "detail" },
      el("a", { href: `${POST}#${card.pattern}` }, "Read the section →")));
}

function showCard({ card, reason }, done = render) {
  screen = "card";
  $("#browse").textContent = "Cards";
  cardShownAt = Date.now();
  const badge = card.type === "recognition" ? "Recognition" : KIND_LABEL[card.kind];
  const article = el("article", { class: "card" },
    el("span", { class: "badge" }, badge),
    el("p", { class: "prompt" }, ...rich(card.prompt)),
    snippet(card.code));
  const controls = el("div", { class: "controls" });
  main.replaceChildren(article, controls);
  if (data.settings.mode === "choice") showChoices(card, reason, article, controls, done);
  else showFlip(card, reason, article, controls, done);
}

function showNext(controls, done) {
  const label = done === render ? "Next" : "Back to cards";
  controls.append(el("button", { class: "primary", id: "next", type: "button",
                                 onclick: () => done() }, label));
  keyHandler = (e) => {
    if (e.key === " " || e.key === "Enter") {
      e.preventDefault();
      done();
    }
  };
}

function showChoices(card, reason, article, controls, done) {
  const options = choiceOptions(card, DECK);
  const buttons = options.map((option, i) => el("button",
    { class: "option", type: "button", onclick: guarded(() => pick(i)) },
    el("span", { class: "key" }, `${i + 1}  `), ...rich(option.text, { links: false })));
  controls.replaceChildren(...buttons);
  keyHandler = (e) => {
    const i = Number(e.key) - 1;
    if (i >= 0 && i < options.length) {
      e.preventDefault();
      pick(i);
    }
  };
  function pick(i) {
    buttons.forEach((b, j) => {
      b.disabled = true;
      if (options[j].correct) b.classList.add("correct");
      else if (j === i) b.classList.add("wrong");
    });
    const correct = options[i].correct;
    answer(card, correct ? 3 : 1, reason);
    article.append(reveal(card, correct ? null : explainWrong(card, options[i].text, DECK)));
    showNext(controls, done);
  }
}

function showFlip(card, reason, article, controls, done) {
  controls.replaceChildren(el("button", { class: "primary", id: "show", type: "button",
                                          onclick: flip }, "Show answer"));
  keyHandler = (e) => {
    if (e.key === " " || e.key === "Enter") {
      e.preventDefault();
      flip();
    }
  };
  function flip() {
    article.append(reveal(card));
    const now = Date.now();
    const intervals = previewIntervals(data.cards[card.id] ?? newCard(now), now,
                                       fsrsOptions(data.settings));
    controls.className = "controls grades";
    controls.replaceChildren(...GRADES.map((label, i) => el("button",
      { class: "grade", type: "button", "data-grade": String(i + 1),
        onclick: guarded(() => grade(i + 1)) },
      el("span", {}, el("span", { class: "key" }, `${i + 1} `), label),
      el("small", {}, formatDuration(intervals[i])))));
    keyHandler = (e) => {
      const i = Number(e.key) - 1;
      if (i >= 0 && i < 4) {
        e.preventDefault();
        grade(i + 1);
      }
    };
  }
  function grade(g) {
    answer(card, g, reason);
    done();
  }
}

function keepStudying() {
  ahead = true;
  aheadDay = startOfLocalDay(Date.now());
  render();
}

function showSummary(s, next, now) {
  screen = "summary";
  const accuracy = s.accuracyToday == null ? "–" : `${Math.round(s.accuracyToday * 100)}%`;
  const nextDue = s.nextDue == null ? "Nothing scheduled yet"
    : `Next card due in ${formatDuration(s.nextDue - now)}`;
  const title = next.reason === "wait"
    ? `Next learning card in ${formatDuration(next.waitMs)}` : "All caught up";
  main.replaceChildren(el("section", { class: "summary" },
    el("h1", {}, title),
    el("ul", { class: "stats" },
      el("li", {}, `Reviewed today: ${s.reviewedToday}`),
      el("li", {}, `Accuracy today: ${accuracy}`),
      el("li", {}, `Cards seen: ${s.seen} of ${s.total}`),
      el("li", {}, nextDue)),
    el("button", { class: "primary", id: "keep", type: "button",
                   onclick: keepStudying }, "Keep studying")));
  if (next.reason === "wait") timer = setTimeout(render, Math.min(next.waitMs, 2 ** 31 - 1) + 50);
}

function showBrowse() {
  screen = "browse";
  clearTimeout(timer);
  keyHandler = null;
  $("#browse").textContent = "Study";
  const now = Date.now();
  updateCounts(now);
  const reviews = new Map();
  for (const e of data.log) reviews.set(e.id, (reviews.get(e.id) ?? 0) + 1);
  const search = el("input", { type: "search", class: "search", placeholder: "Search cards",
                               "aria-label": "Search cards" });
  search.value = browseView.query;
  const answersBox = el("input", { type: "checkbox", id: "show-answers" });
  answersBox.checked = browseView.answers;
  const answersToggle = el("label", { class: "toggle" }, answersBox, "Show answers");
  const groups = Object.entries(DECK.patterns).map(([pattern, title]) => {
    const cards = DECK.cards.filter((c) => c.pattern === pattern);
    const seen = cards.filter((c) => data.cards[c.id]).length;
    const items = cards.map((c) => {
      const badge = c.type === "recognition" ? "Recognition" : KIND_LABEL[c.kind];
      const item = el("li", { class: "browse-card", id: `card-${c.id}` },
        el("span", { class: "badge" }, badge),
        el("p", { class: "browse-prompt" }, ...rich(c.prompt)),
        snippet(c.code),
        el("div", { class: "browse-answer" },
          el("p", { class: "answer" }, ...rich(c.answer)),
          c.detail ? el("p", { class: "detail" }, ...rich(c.detail)) : null),
        el("div", { class: "browse-row" },
          el("p", { class: "status" }, cardStatus(data.cards[c.id], reviews.get(c.id) ?? 0, now)),
          el("button", { class: "secondary study", type: "button",
                         onclick: () => studyFromList(c, pattern) }, "Study")));
      // Raw text (so problem numbers match) plus the rendered text (so titles match).
      item.dataset.text = [c.prompt, c.code ?? "", c.answer, c.detail ?? "", title,
                           item.textContent].join(" ").toLowerCase();
      return item;
    });
    const group = el("details", { class: "browse-group" },
      el("summary", {}, el("strong", {}, title), ` · ${seen}/${cards.length} seen`),
      el("p", { class: "detail" },
        el("a", { href: `${POST}#${pattern}` }, "Read the section →")),
      el("ul", { class: "browse-list" }, ...items));
    group.open = browseView.open.has(pattern);
    group.addEventListener("toggle", () => {
      if (group.open) browseView.open.add(pattern);
      else browseView.open.delete(pattern);
    });
    return group;
  });
  const filter = () => {
    browseView.query = search.value;
    const q = search.value.trim().toLowerCase();
    for (const g of groups) {
      let any = false;
      for (const li of g.querySelectorAll(".browse-card")) {
        const match = !q || li.dataset.text.includes(q);
        li.hidden = !match;
        any ||= match;
      }
      g.hidden = !any;
      if (q) g.open = any;
    }
  };
  search.addEventListener("input", filter);
  if (browseView.query.trim()) filter();
  const section = el("section", { class: "browse" },
    el("h1", {}, `All cards (${DECK.cards.length})`), search, answersToggle, ...groups);
  section.classList.toggle("hide-answers", !browseView.answers);
  answersBox.addEventListener("change", () => {
    browseView.answers = answersBox.checked;
    section.classList.toggle("hide-answers", !browseView.answers);
  });
  main.replaceChildren(section);
  const focus = browseView.focus && document.getElementById(`card-${browseView.focus}`);
  if (focus) {
    focus.scrollIntoView({ block: "center" });
    focus.classList.add("just-studied");
  }
  browseView.focus = null;
}

function studyFromList(card, pattern) {
  browseView.open.add(pattern);
  browseView.focus = card.id;
  showCard({ card, reason: studyReason(data.cards[card.id], Date.now()) }, showBrowse);
}

$("#browse").addEventListener("click", () => {
  if (screen === "browse") render();
  else showBrowse();
});

$("#open-settings").addEventListener("click", () => {
  const s = data.settings;
  form.elements.mode.value = s.mode;
  for (const box of form.querySelectorAll("input[name=types]")) {
    box.checked = s.types.includes(box.value);
  }
  form.elements.newPerDay.value = s.newPerDay;
  form.elements.retention.value = s.retention;
  dialog.showModal();
  if ($("#toast").matches(":popover-open")) showToast();
});

// A number from a text field, or NaN when it is empty or blank.
const parseNumber = (text) => (text.trim() === "" ? NaN : Number(text));

dialog.addEventListener("close", () => {
  const types = [...form.querySelectorAll("input[name=types]:checked")].map((b) => b.value);
  const newPerDay = parseNumber(form.elements.newPerDay.value);
  const retention = parseNumber(form.elements.retention.value);
  const old = data.settings;
  // Only pass a field through when it is valid, so a bad entry keeps the old value.
  const raw = {
    mode: form.elements.mode.value,
    types: types.length ? types : old.types,
    newPerDay: Number.isFinite(newPerDay) && newPerDay >= 0 ? Math.min(Math.round(newPerDay), 500)
      : old.newPerDay,
    retention: retention >= 0.7 && retention <= 0.99 ? retention : old.retention,
  };
  const settings = sanitizeSettings(raw);
  const changed = JSON.stringify(settings) !== JSON.stringify(old);
  data = { ...data, settings };
  if (!types.length) toast("Pick at least one card type; kept the previous choice.");
  if (changed) persist();
  if (changed || forceRender) render();
  forceRender = false;
});

$("#export").addEventListener("click", () => {
  const url = URL.createObjectURL(new Blob([exportJSON(data)], { type: "application/json" }));
  const now = new Date();
  const pad = (n) => String(n).padStart(2, "0");
  const day = `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}`;
  const a = el("a", { href: url, download: `graph-quiz-progress-${day}.json` });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

$("#import-button").addEventListener("click", () => $("#import").click());

$("#import").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  e.target.value = "";
  if (!file) return;
  try {
    const other = parseImport(await file.text());
    const before = data.log.length;
    data = mergeData(data, other, fsrsOptions(data.settings));
    persist();
    toast(`Imported: merged ${data.log.length - before} new reviews.`);
    render();
  } catch (err) {
    toast(err.message);
  }
});

$("#reset").addEventListener("click", () => {
  if (!confirm("Reset all progress? Your review history will be deleted.")) return;
  data = { ...emptyData(), settings: data.settings };
  ahead = false;
  persist();
  forceRender = true;
  dialog.close();
});

document.addEventListener("keydown", (e) => {
  if (dialog.open || e.metaKey || e.ctrlKey || e.altKey) return;
  const inField = e.target.closest?.("input, select, textarea");
  if (inField) return;
  // Enter and Space activate a focused control natively.
  const activation = e.key === "Enter" || e.key === " ";
  if (activation && e.target.closest?.("a, button, label")) return;
  keyHandler?.(e);
});

document.addEventListener("visibilitychange", () => {
  if (document.hidden) return;
  if (ahead && startOfLocalDay(Date.now()) !== aheadDay) ahead = false;
  if (screen === "summary") render();
});

if (recovered) {
  toast("Saved progress couldn't be read, so this started fresh (a backup was kept).");
}
render();
