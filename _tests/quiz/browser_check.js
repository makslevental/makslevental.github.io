// Drives the quiz in headless Chrome at phone and desktop sizes over the DevTools protocol:
// answers cards in both modes, checks layout constraints, saves screenshots, and fails on any
// page error. usage: node browser_check.js <repo root> <screenshot dir>
import { spawn } from "node:child_process";
import { createReadStream, existsSync, mkdirSync, mkdtempSync, rmSync, statSync, writeFileSync }
  from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { extname, join, normalize, resolve } from "node:path";

const root = resolve(process.argv[2]);  // resolved, so the startsWith check below works
const outDir = process.argv[3];
const CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css",
                ".json": "application/json" };
mkdirSync(outDir, { recursive: true });

const server = createServer((req, res) => {
  let path = normalize(decodeURIComponent(new URL(req.url, "http://x").pathname));
  if (path.endsWith("/")) path += "index.html";
  const file = join(root, path);
  if (!file.startsWith(root) || !existsSync(file) || !statSync(file).isFile()) {
    res.writeHead(404).end();
    return;
  }
  res.writeHead(200, { "content-type": TYPES[extname(file)] ?? "application/octet-stream" });
  createReadStream(file).pipe(res);
});
await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
const url = `http://127.0.0.1:${server.address().port}/quiz/`;

const profile = mkdtempSync(join(tmpdir(), "quiz-chrome-"));
const chrome = spawn(CHROME, ["--headless=new", "--remote-debugging-port=0",
  `--user-data-dir=${profile}`, "--no-first-run", "--no-default-browser-check", "about:blank"]);
const browserWs = await new Promise((resolve, reject) => {
  let buffer = "";
  chrome.stderr.on("data", (chunk) => {
    buffer += chunk;
    const m = buffer.match(/DevTools listening on (ws:\/\/\S+)/);
    if (m) resolve(m[1]);
  });
  chrome.on("exit", (code) => reject(new Error(`Chrome exited with ${code}`)));
});
const port = new URL(browserWs).port;
const target = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`,
                                  { method: "PUT" })).json();

const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise((resolve) => ws.addEventListener("open", resolve, { once: true }));
let nextId = 0;
const pending = new Map();
const waiters = new Map();
const errors = [];
ws.addEventListener("message", (event) => {
  const msg = JSON.parse(event.data);
  if (msg.id && pending.has(msg.id)) {
    pending.get(msg.id)(msg);
    pending.delete(msg.id);
  }
  if (msg.method === "Runtime.exceptionThrown") {
    const d = msg.params.exceptionDetails;
    errors.push(d.exception?.description ?? d.text);
  }
  if (msg.method === "Runtime.consoleAPICalled" && msg.params.type === "error") {
    errors.push(msg.params.args.map((a) => a.value ?? a.description).join(" "));
  }
  if (waiters.has(msg.method)) {
    waiters.get(msg.method)();
    waiters.delete(msg.method);
  }
});
const send = (method, params = {}) => new Promise((resolve, reject) => {
  const id = ++nextId;
  pending.set(id, (msg) => (msg.error ? reject(new Error(`${method}: ${msg.error.message}`))
                                      : resolve(msg.result)));
  ws.send(JSON.stringify({ id, method, params }));
});
const event = (method) => new Promise((resolve) => waiters.set(method, resolve));
async function evaluate(expression) {
  const r = await send("Runtime.evaluate",
                       { expression, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) {
    throw new Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text);
  }
  return r.result.value;
}
async function navigate(to) {
  const loaded = event("Page.loadEventFired");
  await send("Page.navigate", { url: to });
  await loaded;
}
async function screenshot(name) {
  const { data } = await send("Page.captureScreenshot", { format: "png" });
  writeFileSync(join(outDir, `${name}.png`), Buffer.from(data, "base64"));
}
// Clicks are ignored for a moment after a card is shown (double-tap guard), so wait it out.
const settle = () => new Promise((resolve) => setTimeout(resolve, 450));
function check(condition, message) {
  if (!condition) throw new Error(message);
}
const LAYOUT = `(() => {
  const small = [...document.querySelectorAll("button:not([hidden]), .back")]
    .filter((b) => b.offsetParent !== null && b.getBoundingClientRect().height < 44)
    .map((b) => b.textContent.trim());
  return { overflow: document.documentElement.scrollWidth > innerWidth, small };
})()`;

try {
  await send("Page.enable");
  await send("Runtime.enable");
  for (const [name, width, height, mobile] of [["phone", 390, 844, true],
                                               ["desktop", 1280, 800, false]]) {
    await send("Emulation.setDeviceMetricsOverride",
               { width, height, deviceScaleFactor: mobile ? 3 : 1, mobile });
    await navigate(url);
    await evaluate("localStorage.clear()");
    await navigate(url);

    // Multiple choice: answer three cards.
    for (let i = 0; i < 3; i++) {
      const n = await evaluate("document.querySelectorAll('.option').length");
      check(n >= 2, `${name}: expected answer options, found ${n}`);
      if (i === 0) await screenshot(`${name}-choice`);
      await settle();
      if (i === 1) {
        // Pick a wrong option on purpose: it should be marked and explained.
        await evaluate(`import("./deck.js").then(({ CARDS }) => {
          const prompt = document.querySelector(".prompt").textContent;
          const card = CARDS.find((c) => c.prompt === prompt);
          [...document.querySelectorAll(".option")]
            .find((b) => b.textContent.slice(b.firstChild.textContent.length)
              !== card.answer.replaceAll(String.fromCharCode(96), "")).click();
        })`);
        check(await evaluate("!!document.querySelector('.option.wrong')"),
              `${name}: wrong pick not marked`);
        check(await evaluate("document.querySelectorAll('.explain').length >= 1"),
              `${name}: no explanation after a wrong pick`);
        await screenshot(`${name}-choice-wrong`);
      } else {
        await evaluate("document.querySelector('.option').click()");
      }
      check(await evaluate(
              "!!document.querySelector('.reveal') && !!document.querySelector('#next')"),
            `${name}: no answer or Next button after picking an option`);
      if (i === 0) await screenshot(`${name}-choice-answered`);
      await evaluate("document.querySelector('#next').click()");
    }
    const layout = await evaluate(LAYOUT);
    check(!layout.overflow, `${name}: page scrolls horizontally`);
    check(layout.small.length === 0, `${name}: touch targets under 44px: ${layout.small}`);

    // Flip mode, set through the stored settings.
    await evaluate(`(() => { const d = JSON.parse(localStorage.getItem("graph-quiz/v1"));
      d.settings.mode = "flip"; localStorage.setItem("graph-quiz/v1", JSON.stringify(d)); })()`);
    await navigate(url);
    await settle();
    await evaluate("document.querySelector('#show').click()");
    const labels = await evaluate(
      "[...document.querySelectorAll('.grade small')].map((s) => s.textContent)");
    check(labels.length === 4 && labels.every((l) => /^\d/.test(l)),
          `${name}: grade labels ${labels}`);
    await screenshot(`${name}-flip`);
    await settle();
    await evaluate("document.querySelector('.grade[data-grade=\"3\"]').click()");
    const reviews = await evaluate(
      "JSON.parse(localStorage.getItem('graph-quiz/v1')).log.length");
    check(reviews === 4, `${name}: expected 4 logged reviews, found ${reviews}`);

    // A second tap right after a card appears must not answer it.
    await evaluate(`(() => { const d = JSON.parse(localStorage.getItem("graph-quiz/v1"));
      d.settings.mode = "choice"; localStorage.setItem("graph-quiz/v1", JSON.stringify(d)); })()`);
    await navigate(url);
    await settle();
    await evaluate("document.querySelector('.option').click()");
    await evaluate("document.querySelector('#next').click()");
    await evaluate("document.querySelector('.option').click()");  // immediately: ignored
    const early = await evaluate(
      "JSON.parse(localStorage.getItem('graph-quiz/v1')).log.length");
    check(early === 5, `${name}: tap right after a new card logged a review (${early} logs)`);
    check(await evaluate("!document.querySelector('.reveal')"),
          `${name}: early tap revealed the answer`);
    await evaluate(`(() => { const d = JSON.parse(localStorage.getItem("graph-quiz/v1"));
      d.settings.mode = "flip"; localStorage.setItem("graph-quiz/v1", JSON.stringify(d)); })()`);
    await navigate(url);

    // Summary: nothing new allowed and nothing due, then "Keep studying".
    await evaluate(`(() => { const d = JSON.parse(localStorage.getItem("graph-quiz/v1"));
      d.settings.newPerDay = 0; for (const c of Object.values(d.cards)) c.due += 864e5 * 30;
      localStorage.setItem("graph-quiz/v1", JSON.stringify(d)); })()`);
    await navigate(url);
    check(await evaluate("!!document.querySelector('#keep')"), `${name}: no summary screen`);
    await screenshot(`${name}-summary`);
    await evaluate("document.querySelector('#keep').click()");
    check(await evaluate("!!document.querySelector('#show')"),
          `${name}: Keep studying showed no card`);

    // Browse view: every card is listed, search filters, and "Study" goes back.
    await evaluate("document.querySelector('#browse').click()");
    const listed = await evaluate("document.querySelectorAll('.browse-card').length");
    const total = await evaluate("import('./deck.js').then(({ CARDS }) => CARDS.length)");
    check(listed === total, `${name}: browse lists ${listed} of ${total} cards`);
    await evaluate(`(() => { const s = document.querySelector('.search');
      s.value = 'dijkstra'; s.dispatchEvent(new Event('input')); })()`);
    const shown = await evaluate(
      "[...document.querySelectorAll('.browse-card')].filter((li) => !li.hidden).length");
    check(shown > 0 && shown < total, `${name}: search shows ${shown} of ${total} cards`);
    await screenshot(`${name}-browse`);
    await evaluate(`(() => { const s = document.querySelector('.search');
      s.value = '2290'; s.dispatchEvent(new Event('input')); })()`);
    check(await evaluate(`[...document.querySelectorAll('.browse-card')]
      .some((li) => !li.hidden && li.querySelector(
        'a[href="https://leetcode.com/problems/minimum-obstacle-removal-to-reach-corner/"]'))`),
          `${name}: problem 2290 isn't linked to LeetCode`);
    await evaluate(`(() => { const s = document.querySelector('.search');
      s.value = 'dijkstra'; s.dispatchEvent(new Event('input')); })()`);
    check((await evaluate(LAYOUT)).overflow === false, `${name}: browse scrolls horizontally`);

    // Study a card from the list (flip mode is on): it's reviewed, then we're back in the list
    // with the search kept and that card highlighted.
    const logLength = "JSON.parse(localStorage.getItem('graph-quiz/v1')).log.length";
    const before = await evaluate(logLength);
    const picked = await evaluate(`(() => {
      const li = [...document.querySelectorAll('.browse-card')].find((x) => !x.hidden);
      li.querySelector('.study').click();
      return li.id; })()`);
    check(await evaluate("!!document.querySelector('.card #show, .card ~ .controls #show')"),
          `${name}: Study didn't open the card`);
    await settle();
    await evaluate("document.querySelector('#show').click()");
    await settle();
    await evaluate("document.querySelector('.grade[data-grade=\"3\"]').click()");
    check(await evaluate(logLength) === before + 1, `${name}: studying from the list didn't log`);
    check(await evaluate(`document.querySelector('.search')?.value === 'dijkstra'
      && document.getElementById('${picked}')?.classList.contains('just-studied')`),
          `${name}: didn't return to the list at the studied card`);
    await screenshot(`${name}-browse-returned`);
    await evaluate("document.querySelector('#browse').click()");
    check(await evaluate("!document.querySelector('.browse')"),
          `${name}: Study didn't leave browse`);

    // Settings dialog opens and fits.
    await evaluate("document.querySelector('#open-settings').click()");
    check(await evaluate("document.querySelector('#settings').open"),
          `${name}: settings didn't open`);
    await screenshot(`${name}-settings`);

    // A toast shown while the modal dialog is open must be in the top layer above it.
    await evaluate(`(() => {
      const input = document.querySelector("#import");
      const transfer = new DataTransfer();
      transfer.items.add(new File(["nope"], "bad.json", { type: "application/json" }));
      input.files = transfer.files;
      input.dispatchEvent(new Event("change"));
    })()`);
    await settle();
    check(await evaluate("document.querySelector('#toast').matches(':popover-open')"),
          `${name}: toast not shown above the settings dialog`);
    await screenshot(`${name}-settings-toast`);
    await evaluate("document.querySelector('#settings').close()");
  }
  check(errors.length === 0, `page errors:\n${errors.join("\n")}`);
  console.log(`browser check passed; screenshots in ${outDir}`);
} finally {
  ws.close();
  const exited = new Promise((resolve) => chrome.on("exit", resolve));
  chrome.kill();
  await exited;  // Chrome writes to the profile until it exits
  server.close();
  rmSync(profile, { recursive: true, force: true });
}
