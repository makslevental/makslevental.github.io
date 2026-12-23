# LeetCode graph patterns quiz: design

Date: 2026-12-23

## Goal

A spaced-repetition web app that quizzes me on the graph patterns from the post
[The fourteen graph patterns that cover (almost) every LeetCode graph problem](/graph-leetcode-patterns/).
It is fully static, hosted on the blog at `/quiz/` (not a blog post), usable on both a phone and a
computer, and keeps all state in the browser's `localStorage`.

## Non-goals

- No server, accounts, or automatic sync between devices (export/import covers that).
- No offline/installable app (no manifest, no service worker): it's a web page.
- No "practice-only" mode: every review updates the schedule.
- The deck is hand-written; it is not generated from the post at build time.

## Architecture

A standalone single-page app in `quiz/` at the repo root, served at `/quiz/`.

- `quiz/index.html` has **no Jekyll front matter**, so Jekyll copies it verbatim (no Liquid,
  no site layout).
- Its own stylesheet, `quiz/quiz.css`: light and dark via `prefers-color-scheme`, reusing the
  blog's palette values for visual consistency, independent of the blog's theme code. A link back
  to the blog.
- Plain JavaScript ES modules, no dependencies, no build step:

| Module | Responsibility | Depends on |
|---|---|---|
| `deck.js` | The cards, the 17 patterns, the confusion map. Data only. | nothing |
| `fsrs.js` | FSRS scheduling: pure functions from (card state, grade, time) to new state. No DOM, no storage. | nothing |
| `store.js` | `localStorage` load/save, settings, review log, export, import with merge. | `fsrs.js` |
| `session.js` | Builds the queue, picks the next card, generates multiple-choice options. | `deck.js`, `fsrs.js` |
| `app.js` | The UI: card screen, summary screen, settings panel, keyboard and touch input. | all of the above |

## Deck

### Patterns

The 17 patterns of the post, with ids matching the post's section anchors: `bfs`, `dfs`,
`topological-sort`, `union-find`, `dijkstra`, `state-space-bfs`, `bipartite`, `mst`,
`bellman-ford`, `zero-one-bfs`, `dag-dp`, `functional-graphs`, `trees`, `tarjan`,
`floyd-warshall`, `eulerian-paths`, `lca`. Each has a display name and a link to its section.

### Cards

```
{ id, type: "recognition" | "recall", kind?, pattern, prompt, answer, detail? }
```

- `id`: stable, hand-picked string (e.g. `"rec-0994"`, `"recall-dijkstra-gotcha"`). Progress is
  keyed on it, so rewording a card keeps its history.
- `pattern`: one of the 17 pattern ids. For recognition cards it is the answer.
- `kind` (recall cards only): `"idea"`, `"gotcha"` or `"complexity"`.
- `answer`: shown in flip mode (for recognition cards: the pattern name).
- `detail` (optional): extra line shown after answering, e.g. the LeetCode number and a link to
  the post section.

Contents (about 150 cards):

- **Recognition, from problems**: one card per LeetCode problem listed in the post (about 90),
  with a one-line *paraphrase* of the problem as the prompt (not LeetCode's text).
- **Recognition, from tells**: one card per "tells" phrase in each section.
- **Recall**: about 3 per pattern: key idea, main gotcha, time complexity.

### Confusion map

A hand-written list of groups of easily confused patterns, used to pick distractors, e.g.
{bfs, zero-one-bfs, dijkstra, state-space-bfs}, {topological-sort, dag-dp, dfs},
{union-find, dfs, mst}, {dijkstra, bellman-ford, floyd-warshall}, {bipartite, bfs, dfs}.

## Answer modes

A setting chooses the mode for all cards:

- **Multiple choice**: 4 options. Correct = FSRS *Good*, wrong = FSRS *Again*. After answering:
  the correct option turns green, a wrong pick red, `detail` appears, and "Next" continues.
- **Flip and self-grade**: "Show answer" reveals `answer` and `detail`, then four grade buttons
  *Again / Hard / Good / Easy*, each labelled with the interval it would give (computed by FSRS).

### Multiple-choice option generation

Generated when the card is shown:

1. Candidates: up to 2 from the correct pattern's confusion groups, then random others.
2. Recognition cards: options are pattern names. Recall cards: options are other patterns'
   answers of the **same `kind`**, preferring confusable patterns.
3. Options are de-duplicated by text, and no distractor may equal the correct answer's text
   (several patterns share answers like O(V + E)). If too few distinct options remain, show fewer
   than 4.
4. The order is shuffled every time.

## Scheduling

- **FSRS**, ported from the official **py-fsrs** scheduler (latest release at implementation time;
  the version and default parameters are recorded in `fsrs.js`): states learning / review /
  relearning, default learning steps (1 min, 10 min) and relearning steps (10 min), target
  retention 0.9, maximum interval 36500 days. Interval fuzzing on in the app.
- Everything is evaluated when the page loads or a card is answered; nothing runs in the
  background.

### Session

1. **Due cards** first (due ≤ now), most overdue first.
2. Then **new cards**, up to the daily limit (default 15). "Today" is the local calendar day,
   computed from the review log; the limit resets at local midnight.
3. Cards in learning/relearning steps reappear in the same session when due. If they are the only
   cards left, show "next card in N min" instead of ending.
4. When nothing is due: a **summary** (reviewed today, accuracy today, cards seen, next due time)
   with a **"Keep studying"** button.

### Keep studying

Serves not-yet-due cards in order of lowest current retrievability, mixed with new cards beyond
the daily limit. These are normal reviews that update the schedule (FSRS accounts for the short
elapsed time). The log marks them `ahead: true`.

## Storage

One versioned `localStorage` key, `"graph-quiz/v1"`:

```
{
  version: 1,
  cards:    { [id]: { due, stability, difficulty, state, step, lastReview, reps, lapses } },
  log:      [ { id, grade, time, mode, ahead } ],   // append-only
  settings: { mode, types, newPerDay, retention }
}
```

- **Export** downloads this object as a JSON file.
- **Import** validates the file (version, shape) and **merges**: union the two logs, de-duplicate
  entries by (id, time, grade), sort by time, and replay through FSRS to rebuild every card's
  state. The replay uses fuzzing off, so merging is deterministic: merging is order-independent
  and merging a file with itself changes nothing. Settings are kept from the current device.
- **Reset progress** (with a confirmation) clears cards and log, keeping settings.

## UI

- **Card screen**: header with counts ("12 due · 5 new · 2 learning"), a badge for the card type
  (Recognition / Key idea / Gotcha / Complexity), the prompt, then the mode's controls.
- **Summary screen** as above.
- **Settings panel** (gear button): answer mode, card types to include, new cards per day, target
  retention, export, import, reset.
- **Phone and computer**: one responsive column; touch targets at least 44px, full-width answer
  and grade buttons near the bottom of the screen; nothing depends on hover; safe-area insets
  respected; no accidental double-tap zoom. Keyboard shortcuts on desktop (1-4 to pick an option
  or grade, Space to show the answer or continue) are extras, never required.

## Error handling

- Missing or unparseable stored data: start fresh, keeping the unreadable copy under a backup key.
- Invalid import file: show an error, change nothing.
- `localStorage` write failure (quota, private browsing): show a warning instead of silently
  losing reviews.
- Deck changes: a card removed from the deck stops appearing (its log entries remain); a new card
  appears as new.

## Testing

In `_tests/quiz/`, run by `_tests/quiz/run.sh`:

1. **FSRS vs py-fsrs**: random review sequences through both; due dates, stability and difficulty
   must match (fuzzing off).
2. **Unit tests** with Node's built-in test runner (no dependencies): queue order, daily new-card
   limit, local-day boundary, multiple-choice generation (correct answer present, no duplicate
   text, distractors from the confusion map first), merge (order-independent; merging with itself
   is a no-op), export/import round trip.
3. **Deck checks**: unique ids, valid patterns, recall cards have a `kind`.
4. **Browser check**: load the page and click through a session at phone and desktop widths.
