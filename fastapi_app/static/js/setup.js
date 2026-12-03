// Setup view: Leaflet map + docked inspector. Edits autosave to the scenario.
import { api } from "./api.js?v=28";
import { h, toast, debounce } from "./ui.js?v=26";
import { tr } from "./i18n.js?v=41";
import { filePicker } from "./compare.js?v=26";

const BASEMAPS = {
  Streets: ["https://tile.openstreetmap.org/{z}/{x}/{y}.png", "© OpenStreetMap"],
  Light: ["https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}.png", "© OpenStreetMap © CARTO"],
  Satellite: ["https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", "© Esri"],
};

const DEFAULT_COMMISSIONING = "2013-01-01";

export function mountSetup(container, scenario, boot, onChange) {
  const params = scenario.params;
  if (scenario.kind === "wind" && params.annual_degradation == null) params.annual_degradation = boot.wind_defaults.annual_degradation;
  const kind = scenario.kind;
  if (kind === "wind") params.turbines.forEach((t) => { if (!t.commissioning_date) t.commissioning_date = DEFAULT_COMMISSIONING; });
  const state = { selected: null, addMode: false, specs: {}, parkFile: null, locInfo: null };   // locInfo: undefined = looking up

  const mapEl = h("div", { id: "map" });
  const mapWrap = h("div", { class: "map-wrap" }, mapEl);
  const inspector = h("aside", { class: "inspector" });
  container.replaceChildren(h("div", { class: "setup" }, mapWrap, inspector));

  const save = debounce(async () => {
    try { await api.updateScenario(scenario.id, { params }); onChange && onChange(); }
    catch (e) { toast(`Save failed: ${e.message}`, "error"); }
  }, 600);

  // ---------------------------------------------------------------- map
  const map = L.map(mapEl, { zoomControl: true }).setView([51.2, 10.4], 6);
  const bases = {};
  for (const [name, [url, attr]] of Object.entries(BASEMAPS)) bases[name] = L.tileLayer(url, { attribution: attr, maxZoom: 19, referrerPolicy: "strict-origin-when-cross-origin" });
  bases.Streets.addTo(map);
  const gridLayer = L.layerGroup();
  const turbineLayer = L.layerGroup().addTo(map);
  const overlays = kind === "wind" ? { "NWP grid points": gridLayer, Turbines: turbineLayer } : {};
  L.control.layers(bases, overlays, { position: "topright" }).addTo(map);

  // search box
  const searchInput = h("input", { placeholder: "Search a place…" });
  const results = h("div", { class: "search-results", hidden: true });
  const doSearch = async () => {
    const q = searchInput.value.trim();
    if (!q) return;
    try {
      const { results: rs } = await api.search(q);
      results.replaceChildren(...(rs.length ? rs : [{ display_name: "No results found (Germany only)", none: true }]).map((r) =>
        h("div", { onclick: () => { if (!r.none) { flyTo(r.lat, r.lon, 11); results.hidden = true; } } }, r.display_name)));
      results.hidden = false;
    } catch (e) { toast(e.message, "error"); }
  };
  searchInput.addEventListener("keydown", (e) => { if (e.key === "Enter") doSearch(); });
  const tools = h("div", { class: "map-tools" },
    h("div", { class: "search", style: "position:relative" }, searchInput, h("button", { onclick: doSearch }, "🔍"), results));
  mapWrap.append(tools);
  L.DomEvent.disableClickPropagation(tools);
  L.DomEvent.disableScrollPropagation(tools);

  // Keep the target visible next to the docked inspector (it is outside the map, so plain flyTo works).
  const flyTo = (lat, lon, z) => map.flyTo([lat, lon], z || map.getZoom(), { duration: 0.6 });

  async function loadGrid() {
    if (kind !== "wind" || !map.hasLayer(gridLayer) || map.getZoom() < 8) { gridLayer.clearLayers(); return; }
    const b = map.getBounds();
    try {
      const { points } = await api.gridPoints({ south: b.getSouth(), west: b.getWest(), north: b.getNorth(), east: b.getEast() });
      gridLayer.clearLayers();
      points.forEach(([la, lo]) => L.circleMarker([la, lo], { radius: 3, color: "#64748b", weight: 1, fillOpacity: 0.5 }).addTo(gridLayer));
    } catch (_) { /* non-critical */ }
  }
  map.on("moveend", debounce(loadGrid, 300));
  map.on("overlayadd overlayremove", loadGrid);

  // ---------------------------------------------------------------- markers
  let solarMarker = null;
  // Solar marker: a small array of tilted panels (2 rows x 3); the map position is the centre of the array.
  function solarIcon() {
    const size = 84;
    const panel = (x, y) => `<rect x="${x}" y="${y}" width="23" height="20" rx="1.5"/>`;
    const cells = [18, 43, 68].flatMap((x) => [panel(x, 22), panel(x, 47)]).join("");
    const svg = `<svg viewBox="0 0 100 100" width="${size}" height="${size}" aria-hidden="true">
      <g class="s-panels" transform="translate(8 0) skewX(-18)">${cells}</g>
      <g class="s-grid" transform="translate(8 0) skewX(-18)"><path d="M18 34 H91 M18 59 H91 M41 22 V67 M66 22 V67"/></g></svg>`;
    return L.divIcon({ className: "", iconSize: [size, size], iconAnchor: [size / 2, size * 0.45], tooltipAnchor: [0, -size * 0.25],
      html: `<div class="solar-mark" style="width:${size}px;height:${size}px">${svg}</div>` });
  }
  function drawSolar() {
    if (solarMarker) map.removeLayer(solarMarker);
    solarMarker = null;
    if (params.lat == null) return;
    solarMarker = L.marker([params.lat, params.lon], { draggable: true, icon: solarIcon() })
      .bindTooltip("Solar plant (drag to move)").addTo(map);
    solarMarker.on("dragend", () => { const p = solarMarker.getLatLng(); setSolar(p.lat, p.lng); });
  }
  async function setSolar(lat, lon) {
    params.lat = +lat.toFixed(5); params.lon = +lon.toFixed(5);
    drawSolar(); loadLoc(); renderInspector(); save();
  }

  // Turbine marker: a small wind turbine (tower + three blades), sized by the model's rotor diameter.
  // The map position is the tower base. Rotor diameters are fetched once per model and cached.
  const diameters = {};
  function turbineSize(model) {
    const d = diameters[model];
    return d ? Math.round(Math.min(104, Math.max(64, d / 1.4))) : 72;
  }
  function loadDiameter(model) {
    if (model in diameters) return;
    diameters[model] = null;
    api.turbineSpecs(model).then((sp) => { diameters[model] = sp.diameter || null; drawTurbines(); }).catch(() => {});
  }
  function pinIcon(i, sel, model) {
    const size = turbineSize(model);
    const blade = (deg) => `<path transform="rotate(${deg} 50 40)" d="M50 40 C45 30 46.5 14 50 4 C53.5 14 55 30 50 40Z"/>`;
    const svg = `<svg viewBox="0 0 100 100" width="${size}" height="${size}" aria-hidden="true">
      <path class="t-tower" d="M47.8 42 L52.2 42 L54 95 L46 95Z"/>
      <g class="t-rotor">${blade(0)}${blade(120)}${blade(240)}<circle cx="50" cy="40" r="4.6" class="t-hub" /></g></svg>`;
    return L.divIcon({ className: "", iconSize: [size, size], iconAnchor: [size / 2, size * 0.94], tooltipAnchor: [0, -size * 0.8],
      html: `<div class="turbine-mark${sel ? " sel" : ""}" style="width:${size}px;height:${size}px">${svg}<span class="t-num">${i + 1}</span></div>` });
  }
  function drawTurbines() {
    turbineLayer.clearLayers();
    if (kind !== "wind") return;
    params.turbines.forEach((t, i) => {
      loadDiameter(t.turbine);
      const m = L.marker([t.lat, t.lon], { draggable: true, icon: pinIcon(i, state.selected === i, t.turbine) })
        .bindTooltip(`#${i + 1} ${t.turbine}`).addTo(turbineLayer);
      m.on("click", () => { state.selected = i; drawTurbines(); renderInspector(); });
      m.on("dragend", () => { const p = m.getLatLng(); t.lat = +p.lat.toFixed(5); t.lon = +p.lng.toFixed(5); renderInspector(); save(); });
    });
  }
  function fitAll() {
    const pts = kind === "wind" ? params.turbines.map((t) => [t.lat, t.lon]) : params.lat != null ? [[params.lat, params.lon]] : [];
    if (pts.length > 1) map.fitBounds(pts, { padding: [60, 60], maxZoom: 13 });
    else if (pts.length === 1) map.setView(pts[0], 11);
  }

  map.on("click", (e) => {
    if (kind === "solar") return setSolar(e.latlng.lat, e.latlng.lng);
    if (!state.addMode) return;
    addTurbine(e.latlng.lat, e.latlng.lng);
  });

  // ---------------------------------------------------------------- wind actions
  const defaults = { turbine: boot.turbine_types[0], hub_height: 100 };
  function addTurbine(lat, lon, extra = {}) {
    params.turbines.push({ lat: +lat.toFixed(5), lon: +lon.toFixed(5), turbine: defaults.turbine,
      hub_height: defaults.hub_height, commissioning_date: DEFAULT_COMMISSIONING, ...extra });
    state.selected = params.turbines.length - 1;
    drawTurbines(); renderInspector(); save();
  }

  // Import turbines from a user's file (CSV / Excel, one row per turbine): pick a park, its turbines are filled in.
  const toBase64 = (buf) => {
    const bytes = new Uint8Array(buf); let bin = "";
    for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
    return btoa(bin);
  };
  async function readParkFile(file) {
    if (!file) return;
    try {
      const d = await api.parseParkFile({ filename: file.name, content_b64: toBase64(await file.arrayBuffer()) });
      state.parkFile = { ...d, selected: "" };
      toast(`${d.parks.length} parks found in ${file.name}`, "ok");
    } catch (e) { state.parkFile = null; toast(e.message, "error"); }
    renderInspector();
  }
  function applyPark(key) {
    const pf = state.parkFile, park = pf.parks.find((p) => p.key === key);
    if (!park) return;
    if (params.turbines.length && !confirm(tr(`Replace the ${params.turbines.length} turbines in this scenario with the ${park.n} turbines of "${park.label}"?`))) {
      renderInspector(); return;                                 // cancelled: keep the current turbines, reset the dropdown
    }
    pf.selected = key;
    params.turbines.splice(0, params.turbines.length, ...park.turbines.map((t) => ({
      lat: t.lat, lon: t.lon, turbine: t.turbine, hub_height: t.hub_height || defaults.hub_height,
      commissioning_date: t.commissioning_date || DEFAULT_COMMISSIONING })));
    state.selected = null; drawTurbines(); fitAll(); renderInspector(); save();
    toast(`${park.n} turbines loaded from ${park.label}`, "ok");
  }
  function importSection() {
    const pf = state.parkFile;
    const tip = "Upload a CSV or Excel file with one row per turbine. Parks are grouped by their park name and park ID columns; pick a park to fill in its turbines.";
    const parts = [h("h3", { style: "display:flex;align-items:center;gap:8px" }, "Import from file",
      h("span", { class: "info-tip", tabindex: "0", role: "img", "aria-label": tip, "data-tip": tip }, "i"))];
    if (!pf) {
      const picker = filePicker(".csv,.txt,.xlsx,.xlsm,.xls");
      picker.input.addEventListener("change", () => readParkFile(picker.input.files[0]));
      parts.push(picker.el);
      return h("div", { class: "sect" }, ...parts);
    }
    const sel = h("select", {}, [h("option", { value: "" }, "Choose a park…"),
      ...pf.parks.map((p) => h("option", { value: p.key, selected: p.key === pf.selected }, `${p.label} · ${p.n} turbine${p.n === 1 ? "" : "s"}`))]);
    sel.addEventListener("change", () => applyPark(sel.value));
    parts.push(h("p", { class: "hint", style: "margin:0 0 8px" }, `${pf.filename} · ${pf.parks.length} parks `,
      h("a", { href: "#", onclick: (e) => { e.preventDefault(); state.parkFile = null; renderInspector(); } }, "Choose another file")),
      field("Park", sel));
    const park = pf.parks.find((p) => p.key === pf.selected);
    const guessed = new Map();
    if (park) park.turbines.filter((t) => t.match === "suggested").forEach((t) => guessed.set(t.source_type, t.turbine));
    if (guessed.size) {
      parts.push(h("p", { class: "hint" }, "Turbine types not found in our list were matched to the closest one. Please check: ",
        [...guessed].map(([from, to]) => h("span", { style: "display:block" }, `“${from}” → ${to}`))));
    }
    if (park && park.turbines.some((t) => !t.hub_height)) parts.push(h("p", { class: "hint" }, `Turbines without a hub height use ${defaults.hub_height} m.`));
    (pf.warnings || []).forEach((w) => parts.push(h("p", { class: "hint" }, w)));
    return h("div", { class: "sect" }, ...parts);
  }

  // ---------------------------------------------------------------- inspector
  function field(label, input, cls = "") { return h("div", { class: `field ${cls}`.trim() }, h("label", {}, label), input); }
  function num(obj, key, opts = {}, after) {
    const i = h("input", { type: "number", step: opts.step ?? "any", min: opts.min, max: opts.max, value: obj[key] ?? "" });
    i.addEventListener("change", () => { obj[key] = i.value === "" ? null : Number(i.value); after && after(); save(); });
    return i;
  }
  function check(label, obj, key, after) {
    const i = h("input", { type: "checkbox" }); i.checked = !!obj[key];
    i.addEventListener("change", () => { obj[key] = i.checked; after && after(); save(); });
    return h("label", { class: "check" }, i, label);
  }
  function turbineSelect(value, onPick) {
    const s = h("select", {}, boot.turbine_types.map((n) => h("option", { value: n, selected: n === value }, n)));
    s.addEventListener("change", () => onPick(s.value));
    return s;
  }

  // ---------------------------------------------------------------- solar location box (place, coordinates, data sources)
  // One element that is filled in place, so a late answer does not rebuild the form (and steal focus from a field).
  const locBox = h("div", { class: "sect" });
  const ICON = (d) => `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${d}</svg>`;
  const ICON_PIN = ICON('<path d="M12 21s-7-6.2-7-11a7 7 0 1 1 14 0c0 4.8-7 11-7 11z"/><circle cx="12" cy="10" r="2.5"/>');
  const ICON_COPY = ICON('<rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V6a2 2 0 0 1 2-2h9"/>');
  const ICON_SUN = ICON('<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M2 12h2M20 12h2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>');
  const ICON_GRID = ICON('<circle cx="6" cy="6" r="1.5"/><circle cx="12" cy="6" r="1.5"/><circle cx="18" cy="6" r="1.5"/><circle cx="6" cy="12" r="1.5"/><circle cx="12" cy="12" r="1.5"/><circle cx="18" cy="12" r="1.5"/><circle cx="6" cy="18" r="1.5"/><circle cx="12" cy="18" r="1.5"/><circle cx="18" cy="18" r="1.5"/>');
  const deg = (v, pos, neg) => `${Math.abs(v).toFixed(4)}° ${v >= 0 ? pos : neg}`;
  let locSeq = 0;

  async function loadLoc() {
    if (kind !== "solar" || params.lat == null) return;
    const seq = ++locSeq;
    state.locInfo = undefined; renderLoc();
    let info = null;
    try { info = await api.solarLocation(params.lat, params.lon); } catch (_) { /* the box also works without it */ }
    if (seq !== locSeq) return;                                   // the pin moved again meanwhile
    state.locInfo = info; renderLoc();
  }

  function sourceRow(icon, label, s) {
    if (!s) return null;
    const detail = s.station_id ? `${tr("station")} ${s.station_id}, ${s.distance_km} km`
      : `${tr("grid point")} ${s.lat.toFixed(2)}°, ${s.lon.toFixed(2)}°, ${s.distance_km} km`;
    return h("div", { class: "loc-row" }, h("span", { class: "loc-ic", html: icon }),
      h("span", { class: "v" }, `${tr(label)} `, h("b", {}, s.source), ` ${detail}`));
  }

  function renderLoc() {
    if (kind !== "solar") return;
    const body = [];
    if (params.lat == null) {
      body.push(h("p", { class: "hint" }, "Click the map to place the plant. Drag the pin to adjust."));
    } else {
      const info = state.locInfo;
      body.push(h("div", { class: "loc-head" },
        h("span", { class: "loc-ic", html: ICON_PIN }),
        h("div", { class: "loc-coord" }, `${deg(params.lat, "N", "S")}, ${deg(params.lon, "E", "W")}`),
        h("button", { class: "icon-btn", type: "button", title: tr("Copy coordinates"), "aria-label": tr("Copy coordinates"), html: ICON_COPY,
          onclick: () => navigator.clipboard.writeText(`${params.lat}, ${params.lon}`).then(() => toast(tr("Copied"))).catch(() => {}) })));
      if (info === undefined) body.push(h("p", { class: "hint" }, "Looking up…"));
      else if (info) body.push(h("div", { class: "loc-rows" }, sourceRow(ICON_SUN, "Irradiance", info.irradiance), sourceRow(ICON_GRID, "Weather", info.weather)));
    }
    locBox.replaceChildren(h("h3", {}, "Location"), ...body);
  }

  function renderInspector() {
    inspector.replaceChildren(...(kind === "wind" ? windInspector() : solarInspector()));
  }

  function solarInspector() {
    renderLoc();
    return [
      locBox,
      h("div", { class: "sect" }, h("h3", {}, "PV system"),
        field("DC rating (W)", num(params, "dc_rating_watts", { min: 1 })),
        h("div", { class: "row" }, field("Tilt (°)", num(params, "surface_tilt", { min: 0, max: 90 })),
          field("Azimuth (°)", num(params, "surface_azimuth", { min: 0, max: 360 }))),
        h("div", { class: "row" }, field("γ Pdc (1/°C)", num(params, "gamma_pdc")), field("Albedo", num(params, "albedo", { min: 0, max: 1 }))),
        field("Inverter efficiency", num(params, "eta_inv_nom", { min: 0.5, max: 1 }))),
    ];
  }

  function windInspector() {
    const sel = state.selected != null ? params.turbines[state.selected] : null;
    const list = h("ul", { class: "turbine-list" }, params.turbines.map((t, i) =>
      h("li", { class: `turbine-item${i === state.selected ? " active" : ""}`, onclick: () => { state.selected = i; drawTurbines(); flyTo(t.lat, t.lon); renderInspector(); } },
        h("span", { class: "badge" }, i + 1),
        h("div", { class: "t" }, h("b", {}, t.turbine), `${t.lat.toFixed(3)}, ${t.lon.toFixed(3)} · ${t.hub_height} m`),
        h("button", { title: "Remove", onclick: (e) => {
          e.stopPropagation(); params.turbines.splice(i, 1);
          state.selected = null; drawTurbines(); renderInspector(); save();
        } }, "✕"))));

    const addBtn = h("button", { class: `btn small${state.addMode ? " primary" : ""}`, onclick: () => {
      state.addMode = !state.addMode; mapEl.style.cursor = state.addMode ? "crosshair" : ""; renderInspector();
    } }, state.addMode ? "Click map to place… (done)" : "+ Place turbines on map");

    const parts = [
      importSection(),
      h("div", { class: "sect" }, h("h3", {}, `Turbines (${params.turbines.length})`),
        h("div", { class: "row" }, field("Turbine Type", turbineSelect(defaults.turbine, (v) => { defaults.turbine = v; }), "center"),
          field("Hub height (m)", (() => { const i = h("input", { type: "number", value: defaults.hub_height, min: 10 }); i.addEventListener("change", () => { defaults.hub_height = Number(i.value) || 100; }); return i; })(), "center")),
        addBtn,
        params.turbines.length ? list : h("p", { class: "hint" }, "No turbines yet. Place them on the map.")),
    ];

    if (sel) {
      parts.push(h("div", { class: "sect" }, h("h3", {}, `Turbine ${state.selected + 1}`),
        field("Model", turbineSelect(sel.turbine, (v) => { sel.turbine = v; drawTurbines(); renderInspector(); save(); }), "center"),
        h("div", { class: "row" }, field("Hub height (m)", num(sel, "hub_height", { min: 10 }), "center"),
          field("Commissioned", (() => { const i = h("input", { type: "date", value: sel.commissioning_date || "" }); i.addEventListener("change", () => { sel.commissioning_date = i.value || null; save(); }); return i; })())),
        h("div", { class: "row" }, field("Latitude", num(sel, "lat", { min: -90, max: 90 }, drawTurbines)), field("Longitude", num(sel, "lon", { min: -180, max: 180 }, drawTurbines)))));
    }

    parts.push(h("div", { class: "sect" }, h("h3", {}, "Losses"),
      check("Wake losses", params, "apply_wake", renderInspector),
      params.apply_wake ? field(`Wake decay constant (k)`, num(params, "wake_decay", { min: 0.01, max: 0.3, step: 0.005 })) : null,
      check("Ageing degradation", params, "apply_ageing", renderInspector),
      params.apply_ageing ? field(`Annual degradation`, num(params, "annual_degradation", { min: 0, max: 0.05, step: 0.0005 }, renderInspector)) : null));
    return parts;
  }

  drawSolar(); drawTurbines(); renderInspector(); fitAll(); loadLoc();
  setTimeout(() => map.invalidateSize(), 50);
  return { destroy: () => map.remove() };
}
