export const state = {
  runId: null,
  runs: [],
  overview: null,
  overviewKey: null,
  mapData: null,
  mapRunId: null,
  topicSort: "emerging",
  trendYear: null,
  selectedDomains: new Set(["ml"]),
  sinceYear: 2020,
};

export function runQuery(prefix = "?") {
  return state.runId !== null ? `${prefix}run_id=${state.runId}` : "";
}

export async function getJSON(url) {
  const res = await fetch(url);
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    throw new Error((body && body.detail) || `HTTP ${res.status}`);
  }
  return res.json();
}

export async function loadOverview(syncSwitcher, { window = "3m", year = null } = {}) {
  const key = `${state.runId ?? "latest"}:${window}:${year ?? ""}`;
  if (!state.overview || state.overviewKey !== key) {
    const params = new URLSearchParams();
    if (state.runId !== null) params.set("run_id", String(state.runId));
    if (year !== null) params.set("year", String(year));
    else if (window !== "3m") params.set("window", window);
    const qs = params.toString();
    const data = await getJSON(`/api/overview${qs ? `?${qs}` : ""}`);
    state.overview = data;
    const actualRun = data.run ? data.run.id : "latest";
    state.overviewKey = `${actualRun}:${window}:${year ?? ""}`;
    syncSwitcher(data.runs, data.run ? data.run.id : null);
  }
  return state.overview;
}

export function renderSparkline(values, growth) {
  if (!values || values.length < 2) return "";
  const w = 112;
  const h = 26;
  const max = Math.max(...values, 1e-9);
  const pts = values.map((v, i) => [
    ((i / (values.length - 1)) * w).toFixed(1),
    (h - 2 - (v / max) * (h - 5)).toFixed(1),
  ]);
  const line = pts.map(([x, y]) => `${x},${y}`).join(" ");
  const color = growth !== null && growth >= 2.5 ? "#f5b942" : growth !== null && growth >= 1.3 ? "#3dd68c" : "#7c9cff";
  return `
    <svg class="sparkline" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" aria-hidden="true">
      <polygon points="0,${h} ${line} ${w},${h}" fill="${color}" fill-opacity="0.12"></polygon>
      <polyline points="${line}" fill="none" stroke="${color}" stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round"></polyline>
    </svg>`;
}

export function renderPaperCard(p, showSimilarity) {
  const url = `https://arxiv.org/abs/${encodeURIComponent(p.arxiv_id)}`;
  const topic =
    p.topic_id !== undefined && p.topic_id !== null
      ? `<a class="pill accent-pill" href="#/topic/${p.topic_id}">${esc(p.topic_name || `Topic ${p.topic_id}`)}</a>`
      : "";
  const sim = showSimilarity ? `<span class="sim-pill">${p.similarity.toFixed(2)}</span>` : "";
  const cites = p.citation_count > 0 ? `<span class="cite-pill">${fmtInt(p.citation_count)} cites</span>` : "";

  return `
    <article class="paper-item">
      <div class="paper-top">
        <a class="paper-title" href="${url}" target="_blank" rel="noopener">${esc(p.title)}</a>
        <div style="display:flex;gap:6px;flex-shrink:0">${cites}${sim}</div>
      </div>
      <div class="paper-meta">
        <span>${esc(p.published_at || "—")}</span>
        <span class="mono-tag">${esc(p.arxiv_id)}</span>
        <span class="cat-tag">${esc(p.primary_category)}</span>
        ${topic}
        <span>${esc(shortAuthors(p.authors))}</span>
      </div>
      <p class="paper-abstract" title="Click to expand">${esc(p.abstract)}</p>
    </article>`;
}

export function bindAbstractToggle(container) {
  container.addEventListener("click", (e) => {
    const abs = e.target.closest(".paper-abstract");
    if (abs) abs.classList.toggle("expanded");
  });
}

export const fmtInt = (n) => Number(n).toLocaleString("en-US");
export const fmtPct = (v) => (v * 100 >= 1 ? `${(v * 100).toFixed(1)}%` : `${(v * 100).toFixed(2)}%`);

export function shortAuthors(raw) {
  if (!raw) return "";
  const list = raw.split(/\s+and\s+/i);
  return list.length <= 3 ? list.join(", ") : `${list.slice(0, 3).join(", ")} +${list.length - 3}`;
}

export function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}
