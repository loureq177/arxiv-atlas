import {
  bindAbstractToggle,
  esc,
  fmtInt,
  fmtPct,
  getJSON,
  loadOverview,
  renderPaperCard,
  renderSparkline,
  runQuery,
  state,
} from "./api.js";

export async function renderOverview(appEl, syncSwitcher) {
  appEl.innerHTML = `<div class="empty-state"><p>Loading topics…</p></div>`;
  const reqWindow = state.topicSort === "yearly" ? "12m" : "3m";
  const reqYear = state.topicSort === "yearly" ? state.trendYear : null;
  const data = await loadOverview(syncSwitcher, { window: reqWindow, year: reqYear });

  if (!data.run) {
    appEl.innerHTML = `
      <div class="empty-state">
        <h2>No topics yet</h2>
        <p>Run a manual refresh or start a custom build in <a href="#/domains" style="color:var(--accent)">Domains</a>.</p>
        <p style="margin-top:14px"><button id="empty-refresh" class="btn-primary">Refresh default atlas</button></p>
        <p id="refresh-error" style="margin-top:8px;font-size:12.5px;color:var(--red)"></p>
      </div>`;
    const btn = document.getElementById("empty-refresh");
    btn.addEventListener("click", async () => {
      btn.disabled = true;
      const errEl = document.getElementById("refresh-error");
      errEl.textContent = "";
      try {
        const res = await fetch("/api/refresh", { method: "POST" });
        if (!res.ok) {
          const body = await res.json().catch(() => ({}));
          errEl.textContent = body.detail || `Refresh failed (HTTP ${res.status})`;
          btn.disabled = false;
          return;
        }
        location.hash = "#/domains";
      } catch (err) {
        errEl.textContent = String(err.message || err);
        btn.disabled = false;
      }
    });
    return;
  }

  const run = data.run;
  const years = data.years || [];
  const hasYearly = Boolean(data.has_yearly || years.length);
  const hasTrends = data.topics.some((t) => t.growth !== null);
  if (state.topicSort === "yearly" && !hasYearly) {
    state.topicSort = "emerging";
    state.trendYear = null;
  }
  if (!hasTrends && state.topicSort !== "largest") state.topicSort = "largest";

  const tw = data.trend_window || { label: "3m vs 12m", short: "3m" };
  let list = data.topics.slice();
  if (state.topicSort === "emerging" || state.topicSort === "yearly") {
    list = list.filter((t) => t.growth !== null).sort((a, b) => b.growth - a.growth);
  } else {
    list.sort((a, b) => b.total_papers - a.total_papers);
  }

  const yearPicker =
    state.topicSort === "yearly" && years.length
      ? `<select id="year-select" class="run-switcher" aria-label="Trend year">
           <option value="" ${state.trendYear === null ? "selected" : ""}>Last 12m</option>
           ${years
             .map(
               (y) =>
                 `<option value="${y}" ${state.trendYear === y ? "selected" : ""}>${y} vs ${y - 1}</option>`
             )
             .join("")}
         </select>`
      : "";

  appEl.innerHTML = `
    <div class="page-head">
      <div>
        <h1 class="page-title">${esc(run.name)}</h1>
        <p class="page-meta">
          ${fmtInt(run.total_papers)} papers since ${esc(run.published_since.slice(0, 4))}
          · ${fmtInt(run.topic_count)} topics
          · ${Math.round(run.unassigned_share * 100)}% unassigned
          ${run.latest_month ? `· up to ${esc(run.latest_month)}` : ""}
        </p>
      </div>
      <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
        <button id="refresh-atlas" class="btn" title="Fetch new papers and rebuild this atlas">Refresh</button>
        ${yearPicker}
        <div class="segmented" role="tablist">
          ${hasTrends ? `<button data-sort="emerging" class="${state.topicSort === "emerging" ? "active" : ""}">3m</button>` : ""}
          ${hasYearly ? `<button data-sort="yearly" class="${state.topicSort === "yearly" ? "active" : ""}">Yearly</button>` : ""}
          <button data-sort="largest" class="${state.topicSort === "largest" ? "active" : ""}">Largest</button>
        </div>
      </div>
    </div>
    <div class="table-wrap">
      <table class="topic-table">
        <thead>
          <tr>
            <th>Topic</th>
            <th class="num">Papers</th>
            <th class="num hide-sm">Share (${esc(tw.label)})</th>
            <th class="num">Growth</th>
            <th class="num hide-sm">24-month trend</th>
          </tr>
        </thead>
        <tbody id="topic-tbody">
          ${list.slice(0, 150).map((t) => topicRow(t, tw.short)).join("")}
        </tbody>
      </table>
    </div>`;

  document.getElementById("topic-tbody").addEventListener("click", (e) => {
    const row = e.target.closest("tr[data-topic-id]");
    if (row) location.hash = `#/topic/${row.dataset.topicId}`;
  });

  appEl.querySelectorAll(".segmented button").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.topicSort = btn.dataset.sort;
      if (state.topicSort !== "yearly") state.trendYear = null;
      renderOverview(appEl, syncSwitcher);
    });
  });

  const refreshBtn = document.getElementById("refresh-atlas");
  if (refreshBtn) {
    refreshBtn.addEventListener("click", async () => {
      refreshBtn.disabled = true;
      refreshBtn.textContent = "Starting…";
      try {
        const res = await fetch(`/api/runs/${run.id}/refresh`, { method: "POST" });
        if (res.ok || res.status === 409) {
          location.hash = "#/domains";
          return;
        }
        const body = await res.json().catch(() => ({}));
        refreshBtn.textContent = body.detail || "Refresh failed";
        refreshBtn.disabled = false;
      } catch {
        refreshBtn.textContent = "Refresh failed";
        refreshBtn.disabled = false;
      }
    });
  }

  const yearSel = document.getElementById("year-select");
  if (yearSel) {
    yearSel.addEventListener("change", () => {
      state.trendYear = yearSel.value ? Number(yearSel.value) : null;
      renderOverview(appEl, syncSwitcher);
    });
  }
}

function topicRow(t, shortLabel = "3m") {
  const cls = t.growth === null ? "" : t.growth >= 2.5 ? "surging" : t.growth >= 1.3 ? "rising" : "";
  const share =
    t.share !== null
      ? `${fmtPct(t.share)}<span class="sub-num">was ${fmtPct(t.share_before)}</span>`
      : `<span class="sub-num">—</span>`;
  const recent =
    t.recent_papers !== null ? `<span class="sub-num">${fmtInt(t.recent_papers)} in ${esc(shortLabel)}</span>` : "";

  return `
    <tr class="topic-row" data-topic-id="${t.topic_id}">
      <td>
        <div class="topic-name">${esc(t.name)}</div>
        <div class="topic-keywords">${esc(t.keywords.slice(0, 6).join(" · "))}</div>
      </td>
      <td class="num">${fmtInt(t.total_papers)}${recent}</td>
      <td class="num hide-sm">${share}</td>
      <td class="num"><span class="growth-pill ${cls}">${t.growth !== null ? `${t.growth.toFixed(1)}×` : "—"}</span></td>
      <td class="num hide-sm">${renderSparkline(t.sparkline, t.growth)}</td>
    </tr>`;
}

export async function renderTopicDetail(appEl, topicId, sort = "recent") {
  appEl.innerHTML = `<div class="empty-state"><p>${sort === "citations" ? "Fetching citation counts from OpenAlex…" : "Loading topic…"}</p></div>`;
  const data = await getJSON(`/api/topics/${topicId}?sort=${sort}&limit=40&offset=0${runQuery("&")}`);
  const t = data.topic;
  let loaded = data.papers.length;

  appEl.innerHTML = `
    <div class="back-row">
      <a href="#/" class="btn">← Topics</a>
      <a href="#/map?topic=${t.topic_id}" class="btn">View on 2D map →</a>
    </div>
    <h1 class="detail-title">${esc(t.name)}</h1>
    <div class="kw-list">${t.keywords.map((k) => `<span class="kw-pill">${esc(k)}</span>`).join("")}</div>
    <div class="stat-row">
      <div class="stat-card"><div class="stat-label">Total papers</div><div class="stat-value">${fmtInt(t.total_papers)}</div></div>
      <div class="stat-card"><div class="stat-label">Last 3 months</div><div class="stat-value">${t.recent_papers !== null ? fmtInt(t.recent_papers) : "—"}</div></div>
      <div class="stat-card"><div class="stat-label">Share (3m vs 12m)</div><div class="stat-value">${t.share !== null ? `${fmtPct(t.share)} vs ${fmtPct(t.share_before)}` : "—"}</div></div>
      <div class="stat-card"><div class="stat-label">Growth</div><div class="stat-value">${t.growth !== null ? `${t.growth.toFixed(1)}×` : "—"}</div></div>
    </div>
    <div class="chart-card">
      <div class="chart-head">
        <div style="display:flex;align-items:center;gap:10px">
          <span id="chart-title" style="font-size:13px;color:var(--muted)">Share of papers</span>
          ${
            (data.yearly || []).length > 1
              ? `<div class="segmented" role="tablist">
                   <button data-chart-mode="monthly" class="active">Monthly</button>
                   <button data-chart-mode="yearly">Yearly</button>
                 </div>`
              : ""
          }
        </div>
        <span class="chart-readout" id="chart-readout"></span>
      </div>
      <div id="chart-host"></div>
    </div>
    <div class="section-bar">
      <h2 class="section-label">${sort === "citations" ? "Most cited papers" : "Recent papers"}</h2>
      <div class="segmented" role="tablist">
        <button data-paper-sort="recent" class="${sort === "recent" ? "active" : ""}">Recent</button>
        <button data-paper-sort="citations" class="${sort === "citations" ? "active" : ""}">Most cited</button>
      </div>
    </div>
    <div class="paper-list" id="paper-list">${data.papers.map((p) => renderPaperCard(p, false)).join("")}</div>
    ${loaded < t.total_papers ? `<button class="btn load-more" id="load-more">Load more papers</button>` : ""}`;

  const chartHost = document.getElementById("chart-host");
  const chartReadout = document.getElementById("chart-readout");
  mountShareChart(chartHost, chartReadout, data.months, data.shares, data.counts, false);

  appEl.querySelectorAll("[data-chart-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      appEl.querySelectorAll("[data-chart-mode]").forEach((b) => b.classList.toggle("active", b === btn));
      if (btn.dataset.chartMode === "yearly") {
        const y = data.yearly || [];
        mountShareChart(
          chartHost,
          chartReadout,
          y.map((r) => r.year),
          y.map((r) => r.share),
          y.map((r) => r.papers),
          true
        );
      } else {
        mountShareChart(chartHost, chartReadout, data.months, data.shares, data.counts, false);
      }
    });
  });

  const listEl = document.getElementById("paper-list");
  bindAbstractToggle(listEl);

  appEl.querySelectorAll("[data-paper-sort]").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (btn.dataset.paperSort !== sort) renderTopicDetail(appEl, topicId, btn.dataset.paperSort);
    });
  });

  const moreBtn = document.getElementById("load-more");
  if (moreBtn) {
    moreBtn.addEventListener("click", async () => {
      moreBtn.disabled = true;
      moreBtn.textContent = "Loading…";
      const next = await getJSON(`/api/topics/${topicId}?sort=${sort}&limit=40&offset=${loaded}${runQuery("&")}`);
      listEl.insertAdjacentHTML("beforeend", next.papers.map((p) => renderPaperCard(p, false)).join(""));
      loaded += next.papers.length;
      if (loaded >= t.total_papers || !next.papers.length) moreBtn.remove();
      else {
        moreBtn.disabled = false;
        moreBtn.textContent = "Load more papers";
      }
    });
  }
}

function mountShareChart(host, readoutEl, labels, shares, counts, isYearly = false) {
  if (!labels.length) return;
  const W = 1000, H = 200, pad = { t: 10, r: 12, b: 26, l: 48 };
  const plotW = W - pad.l - pad.r, plotH = H - pad.t - pad.b;
  const maxVal = Math.max(...shares, 1e-4) * 1.12;
  const n = labels.length;
  const xAt = (i) => pad.l + (n === 1 ? plotW / 2 : (i / (n - 1)) * plotW);
  const yAt = (v) => pad.t + plotH - (v / maxVal) * plotH;
  const pts = shares.map((v, i) => [xAt(i), yAt(v)]);
  const line = pts.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ");

  const yTicks = [0, 0.5, 1].map((f) => {
    const val = maxVal * f, y = yAt(val);
    return `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="rgba(255,255,255,0.06)"/>
            <text x="${pad.l - 8}" y="${y + 4}" text-anchor="end" fill="#6f6f80" font-size="11">${fmtPct(val)}</text>`;
  });
  const xTicks = [];
  if (isYearly) {
    labels.forEach((yr, i) => {
      xTicks.push(`<text x="${xAt(i)}" y="${H - 6}" text-anchor="middle" fill="#6f6f80" font-size="11">${yr}</text>`);
    });
  } else {
    let yrSeen = "";
    labels.forEach((m, i) => {
      if (m.slice(0, 4) !== yrSeen) {
        yrSeen = m.slice(0, 4);
        xTicks.push(`<text x="${xAt(i)}" y="${H - 6}" text-anchor="middle" fill="#6f6f80" font-size="11">${yrSeen}</text>`);
      }
    });
  }
  const dots = isYearly
    ? pts.map(([x, y]) => `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="4" fill="#7c9cff"/>`).join("")
    : "";

  host.innerHTML = `
    <svg class="chart-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">
      <defs><linearGradient id="g" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#7c9cff" stop-opacity="0.28"/><stop offset="100%" stop-color="#7c9cff" stop-opacity="0"/></linearGradient></defs>
      ${yTicks.join("")}${xTicks.join("")}
      <polygon points="${pad.l},${pad.t + plotH} ${line} ${xAt(n - 1).toFixed(1)},${pad.t + plotH}" fill="url(#g)"></polygon>
      <polyline points="${line}" fill="none" stroke="#7c9cff" stroke-width="2" stroke-linejoin="round"></polyline>
      ${dots}
      <line id="cg" x1="0" y1="${pad.t}" x2="0" y2="${pad.t + plotH}" stroke="rgba(255,255,255,0.22)" stroke-dasharray="3 3" visibility="hidden"/>
      <circle id="cd" r="4.5" fill="#7c9cff" stroke="#09090c" stroke-width="2" visibility="hidden"/>
      <rect id="ch" x="${pad.l}" y="${pad.t}" width="${plotW}" height="${plotH}" fill="transparent" style="cursor:crosshair"/>
    </svg>`;

  const svg = host.querySelector("svg"), guide = host.querySelector("#cg"), dot = host.querySelector("#cd");
  const show = (i) => {
    const [cx, cy] = pts[i];
    guide.setAttribute("x1", cx); guide.setAttribute("x2", cx); guide.setAttribute("visibility", "visible");
    dot.setAttribute("cx", cx); dot.setAttribute("cy", cy); dot.setAttribute("visibility", "visible");
    readoutEl.textContent = `${labels[i]}  ·  ${fmtPct(shares[i])}  (${fmtInt(counts[i])} papers)`;
  };
  show(n - 1);
  host.querySelector("#ch").addEventListener("mousemove", (e) => {
    const rect = svg.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (((e.clientX - rect.left) / rect.width) * W - pad.l) / plotW));
    show(Math.round(frac * (n - 1)));
  });
}
