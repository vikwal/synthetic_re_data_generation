// Floating training-progress cards, one per running job (several can be started one after another; the extra ones wait queued).
// They live on <body>, so they keep running while you switch tabs (Workspace, Compare, Pre-trained model) and are restored after a reload.
import { api } from "./api.js?v=28";
import { h } from "./ui.js?v=26";

const KEY = "synth_re_train_jobs";
const items = [];                       // { id, title, t0, job, minimised, done, error, card }
let stack = null, timer = null;
let finishHandler = null;               // set by the Pre-trained model view; returns true if it showed the result itself
let pendingOpen = null;                 // model id to open next time the Models tab is mounted

export const setFinishHandler = (fn) => { finishHandler = fn; };
export const takePending = () => { const p = pendingOpen; pendingOpen = null; return p; };

function save() {
  try {
    const live = items.filter((s) => !s.done && !s.error).map((s) => ({ id: s.id, title: s.title, t0: s.t0 }));
    live.length ? sessionStorage.setItem(KEY, JSON.stringify(live)) : sessionStorage.removeItem(KEY);
  } catch (_) { /* storage unavailable */ }
}

function dismiss(s) {
  const i = items.indexOf(s);
  if (i >= 0) items.splice(i, 1);
  if (s.card) s.card.remove();
  if (!items.length) { clearInterval(timer); timer = null; if (stack) { stack.remove(); stack = null; } }
  save();
}

function render(s) {
  if (!stack) { stack = h("div", { class: "train-stack" }); document.body.append(stack); }
  if (!s.card) { s.card = h("div", { class: "train-pop" }); stack.append(s.card); }
  const { job, title, minimised, done, error } = s;
  const pct = done ? 100 : Math.round(((job && job.progress) || 0) * 100);
  const secs = Math.round((Date.now() - s.t0) / 1000);
  const elapsed = secs >= 60 ? `${Math.floor(secs / 60)} min ${secs % 60} s` : `${secs} s`;
  const card = s.card;
  card.className = `train-pop${done ? " done" : ""}${error ? " failed" : ""}${minimised ? " mini" : ""}`;
  if (minimised) {
    card.replaceChildren(h("button", { class: "tp-mini", type: "button", title: "Show training progress", onclick: () => { s.minimised = false; render(s); } },
      h("span", { class: "tp-ring" }), done ? "Model ready" : error ? "Training failed" : `${title} ${pct}%`));
    return;
  }
  card.replaceChildren(...[
    h("div", { class: "tp-head" },
      h("b", {}, error ? "Training failed" : done ? "Model ready" : title),
      h("span", { class: "tp-actions" },
        done || error ? null : h("button", { type: "button", title: "Minimise", "aria-label": "Minimise", onclick: () => { s.minimised = true; render(s); } }, "–"),
        done || error ? h("button", { type: "button", title: "Close", "aria-label": "Close", onclick: () => dismiss(s) }, "×") : null)),
    error ? h("p", { class: "tp-msg err" }, error)
      : h("div", {},
        h("div", { class: "tp-bar" }, h("div", { style: `width:${pct}%` })),
        h("div", { class: "tp-row" }, h("span", { class: "tp-msg" }, done ? "Saved to your models." : (job && job.message) || "Starting…"),
          h("span", { class: "tp-pct" }, `${pct}%`)),
        done ? null : h("div", { class: "tp-sub" }, `Elapsed ${elapsed}`)),
    done ? h("div", { class: "tp-foot" }, h("button", { class: "btn small primary", type: "button", onclick: () => {
      pendingOpen = s.job.result_id;
      document.querySelector('.nav-btn[data-view="models"]')?.click();
      dismiss(s);
    } }, "View model")) : null,
  ].filter(Boolean));              // replaceChildren would print a null child as the text "null"
}

async function pollOne(s) {
  if (s.done || s.error) return;
  try {
    const job = await api.job(s.id);
    s.job = job;
    if (job.status === "done") {
      s.done = true; save();
      const handled = finishHandler ? finishHandler(job) : false;
      if (handled) { dismiss(s); return; }
    } else if (job.status === "error") {
      s.error = job.error || "Unknown error"; save();
    }
  } catch (_) { /* server busy: try again on the next tick */ }
  if (items.includes(s)) render(s);
}

function poll() {
  items.slice().forEach(pollOne);
  if (!items.some((s) => !s.done && !s.error)) { clearInterval(timer); timer = null; }
}

function start() {
  if (!timer) timer = setInterval(poll, 800);
  poll();
}

export function trackJob(job, { title = "Training model" } = {}) {
  const s = { id: job.id, title, t0: Date.now(), job, minimised: false, done: false, error: null, card: null };
  items.push(s);
  save(); render(s); start();
}

// Resume after a page reload.
try {
  const saved = JSON.parse(sessionStorage.getItem(KEY) || "[]");
  for (const x of Array.isArray(saved) ? saved : []) {
    if (!x || !x.id) continue;
    const s = { id: x.id, title: x.title, t0: x.t0, job: null, minimised: false, done: false, error: null, card: null };
    items.push(s); render(s);
  }
  if (items.length) start();
} catch (_) { /* ignore */ }
