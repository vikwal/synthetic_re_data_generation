// Weather tab: download weather data (ERA5, CAMS, ECMWF, ICON-D2) for an area and a period as CSV or Parquet.
import { api } from "./api.js?v=28";
import { h, toast, debounce, fmt } from "./ui.js?v=26";
import { tr, isDe } from "./i18n.js?v=41";

const BASE = window.BASE_PATH || "";
const ICONS = {
  reanalysis: '<path d="M4 18h16M6 14l3-4 3 3 4-6 2 3"/>',
  forecast: '<path d="M3 15a5 5 0 0 1 9-3 4 4 0 0 1 8 2 3 3 0 0 1-1 6H7a4 4 0 0 1-4-5z"/>',
  satellite: '<circle cx="12" cy="12" r="4"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3M5 5l2 2M17 17l2 2M19 5l-2 2M7 17l-2 2"/>',
};
const svg = (paths, size = 20) =>
  `<svg viewBox="0 0 24 24" width="${size}" height="${size}" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${paths}</svg>`;
const ICON_DL = '<path d="M12 3v12M7 11l5 5 5-5M5 21h14"/>';
const ICON_X = '<path d="M6 6l12 12M18 6L6 18"/>';

const fmtDate = (iso) => new Date(iso + "T00:00:00Z").toLocaleDateString(isDe ? "de-DE" : "en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
const num = (v) => (v === "" || v === null || v === undefined ? null : Number(v));
const sizeText = (mb) => (mb >= 1024 ? `${fmt(mb / 1024, 1)} GB` : `${fmt(mb, mb < 10 ? 1 : 0)} MB`);

// Start a file download without leaving the page (a hidden frame; the server sends the file as an attachment).
function saveFile(url) {
  const f = document.createElement("iframe");
  f.style.display = "none";
  f.src = url;
  document.body.append(f);
  setTimeout(() => f.remove(), 120000);
}

export async function mountWeather(root, { getPin } = {}) {
  let cat;
  try { cat = await api.weatherCatalogue(); } catch (e) { root.replaceChildren(h("div", { class: "wx-wrap" }, h("p", { class: "muted" }, e.message))); return; }
  const st = { ds: (cat.datasets.find((d) => d.ready) || cat.datasets[0]).id, mode: "point", lat: "", lon: "", south: "", north: "", west: "", east: "",
    start: "", end: "", leadFrom: 0, leadTo: 24, levels: new Set(), vars: new Set(), format: "parquet", est: null };
  let timer = null, alive = true;
  const spec = () => cat.datasets.find((d) => d.id === st.ds);

  // ---- persistent nodes (inputs keep focus while the rest updates)
  const groups = [["Forecast", "Forecasting"], ["Reanalysis", "Reanalysis"], ["Satellite-derived", "Satellite"]];   // dataset type -> radio label
  const groupRow = h("div", { class: "wx-groups", role: "radiogroup" });
  const cards = h("div", { class: "wx-cards" });
  const timeline = h("div", { class: "wx-timeline" });
  const areaSeg = h("div", { class: "seg wx-seg" });
  const areaFields = h("div", { class: "wx-area-fields" });
  const start = h("input", { type: "date" }), end = h("input", { type: "date" });
  const fromL = h("label", {}), toL = h("label", {});
  const leadBox = h("div", { class: "wx-lead" });
  const chips = h("div", { class: "wx-chips" });
  const fmtSeg = h("div", { class: "seg wx-seg" });
  const mkTip = () => h("span", { class: "info-tip", tabindex: "0", role: "img", hidden: true }, "i");
  const setTip = (el, text) => {
    el.hidden = !text;
    el.dataset.tip = text || ""; el.setAttribute("aria-label", text || "");
  };
  const areaTip = mkTip(), fmtTip = mkTip();
  const sumBox = h("div", { class: "wx-summary" });
  const btn = h("button", { class: "btn primary wx-go", onclick: () => submit() });
  const list = h("div", { class: "wx-list" });

  function renderGroups() {
    groupRow.replaceChildren(...groups.map(([type, label]) => {
      const input = h("input", { type: "radio", name: "wx-group", value: type, checked: spec().type === type,
        onchange: () => {
          const inGroup = cat.datasets.filter((d) => d.type === type);
          st.ds = (inGroup.find((d) => d.ready) || inGroup[0]).id;
          pickDataset();
        } });
      return h("label", { class: "wx-radio" }, input, tr(label));
    }));
  }

  function renderCards() {
    cards.replaceChildren(...cat.datasets.filter((d) => d.type === spec().type).map((d) => h("button", {
      class: `wx-card${d.id === st.ds && d.ready ? " active" : ""}${d.ready ? "" : " off"}`, type: "button", disabled: !d.ready,
      onclick: () => { st.ds = d.id; pickDataset(); },
    },
    h("span", { class: "wx-card-ic", html: svg(ICONS[d.icon] || ICONS.reanalysis, 22) }),
    h("span", { class: "wx-card-body" },
      h("span", { class: "wx-card-type" }, tr(d.type)),
      h("b", {}, tr(d.name)),
      h("span", { class: "wx-card-sum" }, d.ready ? tr(d.summary) : tr(d.reason || "Not connected yet.")),
      h("span", { class: "wx-card-meta" }, d.ready ? `${fmt(d.n_points, 0)} ${tr("points")} · ${d.step_label || `${d.step_minutes} min`}` : tr("Coming soon"))))));
  }

  function renderTimeline() {
    const d = spec();
    if (!d.ready) { timeline.replaceChildren(); return; }
    const t0 = Date.parse(d.start), t1 = Date.parse(d.end), span = Math.max(1, t1 - t0);
    const a = Math.min(100, Math.max(0, ((Date.parse(st.start || d.start) - t0) / span) * 100));
    const b = Math.min(100, Math.max(0, ((Date.parse(st.end || d.end) - t0) / span) * 100));
    timeline.replaceChildren(
      h("div", { class: "wx-bar" }, h("div", { class: "wx-sel", style: `left:${a}%;width:${Math.max(1, b - a)}%` })),
      h("div", { class: "wx-bar-l" }, h("span", {}, fmtDate(d.start)), h("span", {}, `${tr("Available")}`), h("span", {}, fmtDate(d.end))));
  }

  function renderArea() {
    const single = !!spec().single_only;                              // ICON-D2: one location only
    const modes = single ? [["point", "Coordinates"]] : [["point", "Coordinates"], ["box", "Area"], ["all", "Whole Germany"]];
    if (getPin && getPin()) modes.unshift(["pin", "Selected scenario"]);
    if (!modes.some((m) => m[0] === st.mode)) st.mode = modes[0][0];
    areaSeg.replaceChildren(...modes.map(([m, l]) => h("button", { type: "button", class: st.mode === m ? "active" : "",
      onclick: () => { st.mode = m; renderArea(); update(); } }, tr(l))));
    const f = (label, key, ph) => {
      const input = h("input", { type: "number", step: "any", value: st[key], placeholder: ph, oninput: () => { st[key] = input.value; update(); } });
      return h("div", { class: "field" }, h("label", {}, tr(label)), input);
    };
    if (st.mode === "point") areaFields.replaceChildren(h("div", { class: "wx-row" }, f("Latitude", "lat", "51.00"), f("Longitude", "lon", "10.00")));
    else if (st.mode === "box") areaFields.replaceChildren(h("div", { class: "wx-row" }, f("South", "south", "47.3"), f("North", "north", "55.1")),
      h("div", { class: "wx-row" }, f("West", "west", "5.8"), f("East", "east", "15.1")));
    else if (st.mode === "pin") { const p = getPin(); areaFields.replaceChildren(h("p", { class: "wx-hint" }, `${p.lat.toFixed(4)}, ${p.lon.toFixed(4)}`)); }
    else areaFields.replaceChildren(h("p", { class: "wx-hint" }, tr("Every data point of the dataset.")));
    const oneLoc = st.mode === "point" || st.mode === "pin";
    setTip(areaTip, !oneLoc ? "" : tr(spec().masked
      ? "The nearest data point is used. Your location comes back together with 10 other real park locations, one file each in a ZIP. The files do not say which one is yours."
      : "The nearest data point is used."));
  }

  function renderVars() {
    const d = spec();
    const chip = (v) => h("button", { type: "button", class: `wx-chip${st.vars.has(v.id) ? " on" : ""}`,
      onclick: () => { st.vars.has(v.id) ? st.vars.delete(v.id) : st.vars.add(v.id); renderVars(); update(); } },
    tr(v.label), h("small", {}, v.unit));
    const vars = d.variables || [], names = [...new Set(vars.map((v) => v.group).filter(Boolean))];
    if (d.layered) {                                                  // model layers: first the layer(s), then the inputs
      const layer = (l) => h("button", { type: "button", class: `wx-chip${st.levels.has(l.level) ? " on" : ""}`,
        onclick: () => { st.levels.has(l.level) ? st.levels.delete(l.level) : st.levels.add(l.level); renderVars(); update(); } },
      `L${l.level}`, h("small", {}, `${l.height} m`));
      chips.replaceChildren(
        h("div", { class: "wx-vgroup" }, h("div", { class: "wx-vgroup-h" }, tr("Layer")),
          h("div", { class: "wx-chips wx-layers" }, (d.levels || []).map(layer))),
        h("div", { class: "wx-vgroup" }, h("div", { class: "wx-vgroup-h" }, tr("Inputs")),
          st.levels.size ? h("div", { class: "wx-chips" }, vars.map(chip)) : h("p", { class: "wx-hint" }, tr("Choose a layer first."))));
      return;
    }
    if (!names.length) { chips.replaceChildren(...vars.map(chip)); return; }
    // Datasets with different time steps (ICON-D2): the variables are shown in one block per resolution.
    const blocks = names.map((g) => h("div", { class: "wx-vgroup" }, h("div", { class: "wx-vgroup-h" }, tr(g)),
      h("div", { class: "wx-chips" }, vars.filter((v) => v.group === g).map(chip))));
    const picked = new Set(vars.filter((v) => st.vars.has(v.id)).map((v) => v.group));
    chips.replaceChildren(...blocks);                                 // (a null child would be printed as the text "null")
    if (picked.size > 1) chips.append(h("p", { class: "wx-hint wx-res" }, tr("The file has a row every 15 minutes. The hourly variables are empty between full hours.")));
  }

  function renderFormat() {
    fmtSeg.replaceChildren(...cat.formats.map((f) => h("button", { type: "button", class: st.format === f ? "active" : "",
      onclick: () => { st.format = f; renderFormat(); update(); } }, f.toUpperCase())));
  }

  function renderLead() {
    const d = spec();
    fromL.textContent = d.forecast ? tr("First forecast run") : tr("From");
    toL.textContent = d.forecast ? tr("Last forecast run") : tr("To");
    if (!d.forecast) { leadBox.replaceChildren(); return; }
    const f = (label, key) => {
      const input = h("input", { type: "number", step: "1", min: d.lead_min, max: d.lead_max, value: st[key],
        oninput: () => { st[key] = input.value; update(); } });
      return h("div", { class: "field" }, h("label", {}, tr(label)), input);
    };
    leadBox.replaceChildren(
      h("div", { class: "wx-row" }, f("Lead time from (h)", "leadFrom"), f("Lead time to (h)", "leadTo")),
      h("p", { class: "wx-hint" }, `${fmt(d.runs_per_day, 1)} ${tr("forecast runs per day")} · ${tr("lead times")} ${d.lead_min}–${d.lead_max} h`));
  }

  function pickDataset() {
    const d = spec();
    st.levels = new Set();
    if (d.forecast) { st.leadFrom = d.lead_min; st.leadTo = Math.min(24, d.lead_max); }
    st.vars = new Set(d.default_vars || []);
    st.start = d.end ? new Date(Date.parse(d.end) - 29 * 864e5).toISOString().slice(0, 10) : "";
    if (st.start < d.start) st.start = d.start;
    st.end = d.end;
    for (const i of [start, end]) { i.min = d.start; i.max = d.end; }
    start.value = st.start; end.value = st.end;
    setTip(fmtTip, d.note ? tr(d.note) : "");
    renderGroups(); renderCards(); renderArea(); renderLead(); renderTimeline(); renderVars(); update();
  }

  function request() {
    const area = { mode: st.mode === "pin" ? "point" : st.mode };
    if (st.mode === "pin") { const p = getPin(); area.lat = p.lat; area.lon = p.lon; }
    else if (st.mode === "point") { area.lat = num(st.lat); area.lon = num(st.lon); }
    else if (st.mode === "box") Object.assign(area, { south: num(st.south), north: num(st.north), west: num(st.west), east: num(st.east) });
    const body = { dataset: st.ds, area, start: st.start, end: st.end, variables: [...st.vars], format: st.format };
    if (spec().forecast) Object.assign(body, { lead_from: num(st.leadFrom), lead_to: num(st.leadTo) });
    if (spec().layered) body.levels = [...st.levels];
    return body;
  }

  function renderSummary() {
    const e = st.est, d = spec();
    let body;
    if (!d.ready) body = h("p", { class: "muted" }, tr("This dataset is not available yet."));
    else if (!e) body = h("p", { class: "muted" }, tr("Calculating…"));
    else if (e.error) body = h("p", { class: "wx-err" }, tr(e.error));
    else body = h("div", {},
      h("div", { class: "wx-stats" },
        h("div", {}, h("b", {}, fmt(e.points, 0)), h("span", {}, tr("data points"))),
        h("div", {}, h("b", {}, fmt(e.rows, 0)), h("span", {}, tr("rows"))),
        h("div", {}, h("b", {}, `≈ ${sizeText(e.size_mb)}`), h("span", {}, tr("file size")))),
      e.allowed ? null : h("p", { class: "wx-err" }, tr(e.message || "This request is too large.")));
    sumBox.replaceChildren(body);
    const ok = d.ready && e && !e.error && e.allowed && st.vars.size > 0;
    btn.disabled = !ok;
    btn.replaceChildren(h("span", { html: svg(ICON_DL, 16) }), tr("Prepare download"));
  }

  const refresh = debounce(async () => {
    const d = spec();
    if (!d.ready) { renderSummary(); return; }
    try { st.est = await api.weatherEstimate(request()); } catch (e) { st.est = { error: e.message }; }
    if (alive) renderSummary();
  }, 350);
  function update() {
    st.est = null; renderTimeline(); renderSummary(); refresh();
  }

  async function submit() {
    btn.disabled = true;
    try { await api.weatherDownload(request()); toast(tr("Download is being prepared"), ""); await loadList(); }
    catch (e) { toast(e.message, "error"); }
    renderSummary();
  }

  // ---- recent downloads
  const stateLabel = { queued: "Queued", running: "Preparing", ready: "Ready", error: "Failed" };
  function row(m) {
    const r = m.request || {}, dset = cat.datasets.find((d) => d.id === r.dataset);
    const a = r.area || {};
    const where = a.hidden ? tr("Location hidden") : a.mode === "all" ? tr("Whole Germany") : a.mode === "box" ? `${a.south}–${a.north} N, ${a.west}–${a.east} E` : `${(+a.lat).toFixed(3)}, ${(+a.lon).toFixed(3)}`;
    let right;
    if (m.status === "ready") right = h("a", { class: "btn small primary", href: `${BASE}/api/weather/downloads/${m.id}/file`, onclick: (e) => { e.preventDefault(); saveFile(`${BASE}/api/weather/downloads/${m.id}/file`); } }, h("span", { html: svg(ICON_DL, 14) }), tr("Download"));
    else if (m.status === "error") right = h("span", { class: "wx-err" }, tr(m.error || "Failed"));
    else right = h("div", { class: "wx-prog" }, h("div", { class: "wx-prog-bar" }, h("i", { style: `width:${Math.round((m.progress || 0) * 100)}%` })), h("small", {}, m.message ? tr(m.message) : tr(stateLabel[m.status])));
    return h("div", { class: `wx-item ${m.status}` },
      h("div", { class: "wx-item-main" },
        h("b", {}, dset ? tr(dset.name) : r.dataset),
        h("span", {}, `${where} · ${r.start} → ${r.end} · ${(r.variables || []).length} ${tr("variables")} · ${(r.format || "").toUpperCase()}${m.files ? ` · ${m.files} ${tr("files")} (ZIP)` : ""}`),
        m.status === "ready" ? h("span", {}, `${fmt(m.rows, 0)} ${tr("rows")} · ${sizeText((m.size_bytes || 0) / 1048576)}`) : null),
      right,
      h("button", { class: "icon-btn wx-x", type: "button", title: tr("Remove"), html: svg(ICON_X, 14),
        onclick: async () => { try { await api.weatherDelete(m.id); } catch (e) { toast(e.message, "error"); } loadList(); } }));
  }
  async function loadList() {
    clearTimeout(timer);
    let items = [];
    try { items = (await api.weatherDownloads()).downloads || []; } catch (_) { /* keep the old list */ }
    if (!alive) return;
    list.replaceChildren(...(items.length ? items.map(row) : [h("p", { class: "muted" }, tr("No downloads yet."))]));
    if (items.some((m) => m.status === "queued" || m.status === "running")) timer = setTimeout(loadList, 2000);
  }

  // ---- layout
  const step = (n, title, tip, ...kids) => h("div", { class: "field wx-step" }, h("div", { class: "step-label" }, h("span", { class: "step-num" }, n), tr(title), tip || null), h("div", { class: "wx-box" }, ...kids));
  root.replaceChildren(h("div", { class: "wx-wrap" },
    h("div", { class: "card ml-card run-picker wx-main" },
      h("div", { class: "run-picker-head" }, h("h3", {}, tr("Weather data")),
        h("p", {}, tr("Download reanalysis, satellite and forecast data for any area and period, as CSV or Parquet."))),
      step(1, "Choose a dataset", null, groupRow, cards),
      h("div", { class: "wx-grid" },
        h("div", {}, step(2, "Area", areaTip, areaSeg, areaFields), step(3, "Period", null, timeline, h("div", { class: "wx-row" },
          h("div", { class: "field" }, fromL, start), h("div", { class: "field" }, toL, end)), leadBox)),
        h("div", {}, step(4, "Variables", null, chips), step(5, "Format", fmtTip, fmtSeg))),
      h("div", { class: "wx-foot" }, sumBox, btn)),
    h("div", { class: "card ml-card run-picker wx-recent" },
      h("div", { class: "run-picker-head" }, h("h3", {}, tr("Recent downloads"))), list)));

  start.addEventListener("change", () => { st.start = start.value; update(); });
  end.addEventListener("change", () => { st.end = end.value; update(); });
  renderArea(); renderFormat(); pickDataset(); loadList();
  return () => { alive = false; clearTimeout(timer); };
}
