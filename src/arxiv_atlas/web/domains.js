import { esc, fmtInt, getJSON, state } from "./api.js";

export async function renderDomains(appEl, syncSwitcher, switchRun) {
  appEl.innerHTML = `<div class="empty-state"><p>Loading domains…</p></div>`;
  let pollTimer = null;

  const paint = async () => {
    const data = await getJSON("/api/domains");
    syncSwitcher(data.runs, state.runId || (data.runs[0] ? data.runs[0].id : null));
    const running = data.jobs.some((j) => j.status === "running");
    const byKey = new Map(data.domains.map((d) => [d.key, d]));
    const majors = data.domains.filter((d) => d.featured);
    const subjects = data.domains.filter((d) => !d.featured);

    const jobsHtml = data.jobs
      .slice(0, 2)
      .map((j) => {
        const pct = Math.round((j.progress || 0) * 100);
        const cls = j.status === "done" ? "done" : j.status === "failed" ? "failed" : "";
        return `
          <div class="job-card">
            <div class="job-top">
              <strong>${esc(j.name)}</strong>
              <span class="stage-pill ${cls}">${esc(j.stage)} · ${pct}%</span>
            </div>
            <div class="progress-track"><div class="progress-fill ${cls}" style="width:${Math.max(pct, j.status === "running" ? 4 : pct)}%"></div></div>
            <div style="display:flex;justify-content:space-between;align-items:center;margin-top:8px">
              <span style="font-size:12px;color:var(--muted)">${esc(j.detail)}</span>
              ${j.run_id ? `<button class="btn" data-open-run="${j.run_id}">Open →</button>` : ""}
            </div>
          </div>`;
      })
      .join("");

    appEl.innerHTML = `
      <div class="page-head">
        <div>
          <h1 class="page-title">Domains</h1>
          <p class="page-meta">Switch saved atlases or combine any arXiv fields into a new one.</p>
        </div>
      </div>

      <div class="domains-grid">
        <section>
          <div class="section-bar"><h2 class="section-label">Saved atlases (${data.runs.length})</h2></div>
          <div class="run-list">
            ${
              data.runs.length
                ? data.runs
                    .map(
                      (r) => `
                      <div class="run-row ${r.id === state.runId ? "active-run" : ""}">
                        <div style="min-width:0">
                          <div class="topic-name">${esc(r.name)}${r.id === state.runId ? ` <span class="pill accent-pill">Active</span>` : ""}</div>
                          <div class="topic-keywords">${fmtInt(r.total_papers)} papers · ${fmtInt(r.topic_count)} topics · since ${esc(r.published_since.slice(0, 4))}</div>
                        </div>
                        <div style="display:flex;gap:6px;flex-shrink:0">
                          <button class="btn" data-open-run="${r.id}">Open</button>
                          <button class="btn" data-refresh-run="${r.id}" ${running ? "disabled" : ""} title="Fetch new papers and rebuild this atlas">Refresh</button>
                          ${data.runs.length > 1 ? `<button class="btn" data-delete-run="${r.id}" title="Delete">×</button>` : ""}
                        </div>
                      </div>`
                    )
                    .join("")
                : `<div style="padding:20px;color:var(--muted)">No atlases yet.</div>`
            }
          </div>
          ${jobsHtml}
        </section>

        <section class="panel">
          <h2 class="section-label">Build new atlas</h2>
          <div class="major-pills" id="major-pills">
            ${majors
              .map(
                (d) => `
                <button type="button" class="major-pill ${state.selectedDomains.has(d.key) ? "selected" : ""}" data-domain="${esc(d.key)}">
                  <span>${esc(d.label)}</span>
                  <span class="mono-tag">${state.selectedDomains.has(d.key) ? "✓" : "+"}</span>
                </button>`
              )
              .join("")}
          </div>

          <div class="combo-wrap">
            <input id="subject-search" class="input" type="search"
              placeholder="+ Search any of ${subjects.length} arXiv subjects (e.g. q-bio.NC, quant-ph, astro-ph.CO)…"
              autocomplete="off">
            <div id="subject-dropdown" class="combo-list" hidden></div>
          </div>

          <div id="selected-tray" class="selected-tray"></div>

          <div class="build-bar">
            <div style="display:flex;align-items:center;gap:8px">
              <label for="since-year" style="font-size:12.5px;color:var(--muted)">Since</label>
              <select id="since-year" class="run-switcher">
                ${[2020, 2022, 2024, 2025].map((yr) => `<option value="${yr}" ${state.sinceYear === yr ? "selected" : ""}>${yr}</option>`).join("")}
              </select>
            </div>
            <button id="start-build" class="btn-primary" ${running || !state.selectedDomains.size ? "disabled" : ""}>
              ${running ? "Building…" : `Build atlas (${state.selectedDomains.size})`}
            </button>
          </div>
          <div id="build-error" style="margin-top:8px;font-size:12.5px;color:var(--red)"></div>
        </section>
      </div>`;

    const input = document.getElementById("subject-search");
    const dropdown = document.getElementById("subject-dropdown");
    const tray = document.getElementById("selected-tray");
    const buildBtn = document.getElementById("start-build");

    const syncUI = () => {
      document.querySelectorAll("#major-pills [data-domain]").forEach((el) => {
        const sel = state.selectedDomains.has(el.dataset.domain);
        el.classList.toggle("selected", sel);
        el.querySelector(".mono-tag").textContent = sel ? "✓" : "+";
      });
      tray.innerHTML = Array.from(state.selectedDomains)
        .map((k) => `<span class="selected-pill">${esc((byKey.get(k) || { label: k }).label)}<button type="button" data-rm="${esc(k)}">×</button></span>`)
        .join("");
      if (!running) {
        buildBtn.disabled = !state.selectedDomains.size;
        buildBtn.textContent = `Build atlas (${state.selectedDomains.size})`;
      }
    };

    const showDropdown = () => {
      const q = input.value.trim().toLowerCase();
      const hits = q
        ? subjects.filter((s) => s.key.toLowerCase().includes(q) || s.label.toLowerCase().includes(q) || s.group.toLowerCase().includes(q)).slice(0, 30)
        : subjects.filter((_, i) => i % 5 === 0).slice(0, 20);
      dropdown.innerHTML = hits.length
        ? hits
            .map((s) => {
              const sel = state.selectedDomains.has(s.key);
              return `<button type="button" class="combo-item" data-domain="${esc(s.key)}"><div class="combo-item-row"><span>${esc(s.label)}</span><span class="mono-tag">${sel ? "✓" : esc(s.group)}</span></div></button>`;
            })
            .join("")
        : `<div class="combo-item" style="color:var(--muted)">No matching subjects</div>`;
      dropdown.hidden = false;
    };

    const toggle = (key) => {
      if (state.selectedDomains.has(key)) state.selectedDomains.delete(key);
      else state.selectedDomains.add(key);
      syncUI();
    };

    document.getElementById("major-pills").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-domain]");
      if (btn) toggle(btn.dataset.domain);
    });
    input.addEventListener("focus", showDropdown);
    input.addEventListener("input", showDropdown);
    dropdown.addEventListener("click", (e) => {
      const item = e.target.closest("[data-domain]");
      if (item) { toggle(item.dataset.domain); input.value = ""; dropdown.hidden = true; }
    });
    const onDocClick = (e) => { if (!e.target.closest(".combo-wrap")) dropdown.hidden = true; };
    document.addEventListener("click", onDocClick);

    tray.addEventListener("click", (e) => {
      const rm = e.target.closest("[data-rm]");
      if (rm) toggle(rm.dataset.rm);
    });
    document.getElementById("since-year").addEventListener("change", (e) => { state.sinceYear = Number(e.target.value); });

    buildBtn.addEventListener("click", async () => {
      const errEl = document.getElementById("build-error");
      errEl.textContent = "";
      try {
        const res = await fetch("/api/domains/build", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ domain_keys: Array.from(state.selectedDomains), since_year: state.sinceYear }),
        });
        if (!res.ok) {
          const body = await res.json().catch(() => ({}));
          errEl.textContent = body.detail || `Build failed (HTTP ${res.status})`;
          return;
        }
        await paint();
      } catch (err) { errEl.textContent = String(err.message || err); }
    });

    appEl.querySelectorAll("[data-open-run]").forEach((b) => b.addEventListener("click", () => switchRun(Number(b.dataset.openRun), "#/")));
    appEl.querySelectorAll("[data-refresh-run]").forEach((b) => b.addEventListener("click", async () => {
      const errEl = document.getElementById("build-error");
      errEl.textContent = "";
      const rid = Number(b.dataset.refreshRun);
      try {
        const res = await fetch(`/api/runs/${rid}/refresh`, { method: "POST" });
        if (!res.ok) {
          const body = await res.json().catch(() => ({}));
          errEl.textContent = body.detail || `Refresh failed (HTTP ${res.status})`;
          return;
        }
        await paint();
      } catch (err) { errEl.textContent = String(err.message || err); }
    }));
    appEl.querySelectorAll("[data-delete-run]").forEach((b) => b.addEventListener("click", async () => {
      const rid = Number(b.dataset.deleteRun);
      await fetch(`/api/runs/${rid}`, { method: "DELETE" });
      if (state.runId === rid) state.runId = null;
      await paint();
    }));

    syncUI();
    if (pollTimer) clearTimeout(pollTimer);
    if (running) pollTimer = setTimeout(paint, 2500);
    return () => { document.removeEventListener("click", onDocClick); if (pollTimer) clearTimeout(pollTimer); };
  };

  let innerCleanup = await paint();
  return () => { if (innerCleanup) innerCleanup(); if (pollTimer) clearTimeout(pollTimer); };
}
