import { esc, fmtInt, getJSON, runQuery, state } from "./api.js";

export async function renderMap(appEl, initialTopic) {
  appEl.innerHTML = `<div class="empty-state" style="margin:32px auto;max-width:480px"><p>Loading 2D map…</p></div>`;

  if (!state.mapData || state.mapRunId !== state.runId) {
    const map = await getJSON(`/api/map${runQuery()}`);
    state.mapData = map;
    state.mapRunId = map.run_id;
  }
  const map = state.mapData;
  if (!map.ids.length) {
    appEl.innerHTML = `<div class="empty-state" style="margin:32px auto;max-width:480px"><h2>Map not ready</h2><p>Build or refresh an atlas first.</p></div>`;
    return null;
  }

  let selectedTopic = initialTopic;
  const centroidById = new Map(map.centroids.map((c) => [c.topic_id, c]));
  const initialName = selectedTopic !== null && centroidById.has(selectedTopic)
    ? centroidById.get(selectedTopic).name
    : "";

  appEl.innerHTML = `
    <div class="map-shell">
      <canvas class="map-canvas" id="map-canvas"></canvas>
      <div class="map-hud">
        <div class="map-search-box">
          <input id="map-search" class="map-search-input" type="text"
            placeholder="Find topic on map (${fmtInt(map.centroids.length)} topics)…"
            value="${esc(initialName)}" autocomplete="off">
          <button id="map-search-clear" class="map-search-clear" title="Clear" ${selectedTopic === null ? "hidden" : ""}>×</button>
          <div id="map-results" class="map-results" hidden></div>
        </div>
        <button class="map-btn" id="map-reset">Reset</button>
        <a class="map-btn" id="map-open-topic" style="display:${selectedTopic !== null ? "inline-flex" : "none"}" href="${selectedTopic !== null ? `#/topic/${selectedTopic}` : "#/"}">Open topic →</a>
      </div>
      <div class="map-legend">${fmtInt(map.ids.length)} sampled papers · scroll to zoom · click a point to inspect</div>
      <div class="map-inspector" id="map-inspector" hidden></div>
    </div>`;

  const canvas = document.getElementById("map-canvas");
  const ctx = canvas.getContext("2d");
  const mapSearch = document.getElementById("map-search");
  const mapClear = document.getElementById("map-search-clear");
  const mapResults = document.getElementById("map-results");
  const openTopicBtn = document.getElementById("map-open-topic");
  const inspector = document.getElementById("map-inspector");

  const n = map.x.length;
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (let i = 0; i < n; i++) {
    if (map.x[i] < minX) minX = map.x[i];
    if (map.x[i] > maxX) maxX = map.x[i];
    if (map.y[i] < minY) minY = map.y[i];
    if (map.y[i] > maxY) maxY = map.y[i];
  }
  const spanX = Math.max(maxX - minX, 1e-3), spanY = Math.max(maxY - minY, 1e-3);
  const midX = (minX + maxX) / 2, midY = (minY + maxY) / 2;

  const colors = new Map();
  const topicColor = (tid) => {
    if (tid < 0) return "rgba(130, 136, 156, 0.13)";
    let c = colors.get(tid);
    if (!c) {
      c = `hsla(${((tid * 137.508) % 360).toFixed(0)}, 68%, 64%, 0.74)`;
      colors.set(tid, c);
    }
    return c;
  };

  let width = 0, height = 0, dpr = 1, baseScale = 1, activePointIdx = -1, rafId = 0;
  let cam = { cx: midX, cy: midY, scale: 1 };

  const fitCamera = () => {
    baseScale = Math.min((width - 128) / spanX, (height - 128) / spanY);
    cam = { cx: midX, cy: midY, scale: baseScale };
  };
  const toSX = (wx) => (wx - cam.cx) * cam.scale + width / 2;
  const toSY = (wy) => (cam.cy - wy) * cam.scale + height / 2;
  const toWX = (sx) => (sx - width / 2) / cam.scale + cam.cx;
  const toWY = (sy) => cam.cy - (sy - height / 2) / cam.scale;
  const scheduleDraw = () => {
    if (!rafId) rafId = requestAnimationFrame(() => { rafId = 0; draw(); });
  };

  const focusTopic = (tid) => {
    selectedTopic = tid;
    const c = centroidById.get(tid);
    if (c) {
      mapSearch.value = c.name;
      cam.cx = c.x; cam.cy = c.y; cam.scale = Math.max(cam.scale, baseScale * 3.0);
    }
    mapClear.hidden = false; mapResults.hidden = true;
    openTopicBtn.href = `#/topic/${tid}`; openTopicBtn.style.display = "inline-flex";
    history.replaceState(null, "", `#/map?topic=${tid}`);
    scheduleDraw();
  };

  const updateDropdown = () => {
    const q = mapSearch.value.trim().toLowerCase();
    const matches = q
      ? map.centroids.filter((c) => c.name.toLowerCase().includes(q) || (c.keywords || []).some((k) => k.toLowerCase().includes(q))).slice(0, 20)
      : map.centroids.slice(0, 25);
    mapResults.innerHTML = matches.length
      ? matches.map((c) => `<div class="map-result-item" data-tid="${c.topic_id}"><div>${esc(c.name)}</div><div class="map-result-sub">${fmtInt(c.count)} papers · ${esc((c.keywords || []).slice(0, 4).join(" · "))}</div></div>`).join("")
      : `<div class="map-result-item"><div class="map-result-sub">No matching topics</div></div>`;
    mapResults.hidden = false;
  };

  mapSearch.addEventListener("focus", updateDropdown);
  mapSearch.addEventListener("input", () => { mapClear.hidden = !mapSearch.value; updateDropdown(); });
  mapSearch.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      const first = mapResults.querySelector("[data-tid]");
      if (first) { e.preventDefault(); focusTopic(Number(first.dataset.tid)); }
    } else if (e.key === "Escape") mapResults.hidden = true;
  });
  mapResults.addEventListener("click", (e) => {
    const item = e.target.closest("[data-tid]");
    if (item) focusTopic(Number(item.dataset.tid));
  });
  mapClear.addEventListener("click", () => {
    selectedTopic = null; mapSearch.value = ""; mapClear.hidden = true; mapResults.hidden = true;
    openTopicBtn.style.display = "none"; history.replaceState(null, "", "#/map"); scheduleDraw();
  });

  function draw() {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#07070a";
    ctx.fillRect(0, 0, width, height);
    const sz = Math.max(1.5, Math.min(3.8, Math.sqrt(cam.scale / 24))), half = sz / 2;

    if (selectedTopic !== null) {
      ctx.fillStyle = "rgba(130, 136, 156, 0.10)";
      for (let i = 0; i < n; i++) {
        if (map.topic[i] === selectedTopic) continue;
        const sx = toSX(map.x[i]), sy = toSY(map.y[i]);
        if (sx >= -4 && sx <= width + 4 && sy >= -4 && sy <= height + 4) ctx.fillRect(sx - half, sy - half, sz, sz);
      }
      ctx.fillStyle = "#7c9cff";
      const hs = sz + 1.4, hh = hs / 2;
      for (let i = 0; i < n; i++) {
        if (map.topic[i] !== selectedTopic) continue;
        const sx = toSX(map.x[i]), sy = toSY(map.y[i]);
        if (sx >= -4 && sx <= width + 4 && sy >= -4 && sy <= height + 4) ctx.fillRect(sx - hh, sy - hh, hs, hs);
      }
    } else {
      ctx.fillStyle = "rgba(130, 136, 156, 0.12)";
      for (let i = 0; i < n; i++) {
        if (map.topic[i] >= 0) continue;
        const sx = toSX(map.x[i]), sy = toSY(map.y[i]);
        if (sx >= -4 && sx <= width + 4 && sy >= -4 && sy <= height + 4) ctx.fillRect(sx - half, sy - half, sz, sz);
      }
      for (let i = 0; i < n; i++) {
        const tid = map.topic[i];
        if (tid < 0) continue;
        const sx = toSX(map.x[i]), sy = toSY(map.y[i]);
        if (sx >= -4 && sx <= width + 4 && sy >= -4 && sy <= height + 4) {
          ctx.fillStyle = topicColor(tid);
          ctx.fillRect(sx - half, sy - half, sz, sz);
        }
      }
    }

    if (activePointIdx >= 0) {
      ctx.beginPath();
      ctx.arc(toSX(map.x[activePointIdx]), toSY(map.y[activePointIdx]), 6.5, 0, Math.PI * 2);
      ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.stroke();
    }

    const zoom = cam.scale / Math.max(baseScale, 1e-6);
    const limit = selectedTopic !== null ? 1 : Math.min(map.centroids.length, Math.round(42 * Math.pow(zoom, 1.55)));
    const targets = selectedTopic !== null ? map.centroids.filter((c) => c.topic_id === selectedTopic) : map.centroids.slice(0, limit);
    ctx.font = "500 11.5px ui-sans-serif, system-ui, -apple-system, sans-serif";
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    const placed = [];
    for (const c of targets) {
      const sx = toSX(c.x), sy = toSY(c.y);
      if (sx < 40 || sx > width - 40 || sy < 40 || sy > height - 40) continue;
      const w = ctx.measureText(c.name).width + 16, h = 21;
      const box = { x1: sx - w / 2 - 2, y1: sy - h / 2 - 2, x2: sx + w / 2 + 2, y2: sy + h / 2 + 2 };
      if (selectedTopic === null && placed.some((b) => !(box.x2 < b.x1 || box.x1 > b.x2 || box.y2 < b.y1 || box.y1 > b.y2))) continue;
      placed.push(box);
      ctx.beginPath(); ctx.roundRect(sx - w / 2, sy - h / 2, w, h, 6);
      ctx.fillStyle = "rgba(10, 10, 14, 0.84)"; ctx.fill();
      ctx.strokeStyle = selectedTopic !== null ? "rgba(124, 156, 255, 0.55)" : "rgba(255, 255, 255, 0.08)";
      ctx.lineWidth = 1; ctx.stroke();
      ctx.fillStyle = selectedTopic !== null ? "#fff" : "rgba(240, 240, 245, 0.92)";
      ctx.fillText(c.name, sx, sy + 0.5);
    }
  }

  let dragging = false, moved = false, lastX = 0, lastY = 0;
  canvas.addEventListener("mousedown", (e) => { mapResults.hidden = true; dragging = true; moved = false; lastX = e.clientX; lastY = e.clientY; });
  const onMove = (e) => {
    if (!dragging) return;
    const dx = e.clientX - lastX, dy = e.clientY - lastY;
    if (Math.abs(dx) > 2 || Math.abs(dy) > 2) moved = true;
    lastX = e.clientX; lastY = e.clientY;
    cam.cx -= dx / cam.scale; cam.cy += dy / cam.scale;
    scheduleDraw();
  };
  const onUp = () => { dragging = false; };
  window.addEventListener("mousemove", onMove);
  window.addEventListener("mouseup", onUp);

  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    const r = canvas.getBoundingClientRect(), sx = e.clientX - r.left, sy = e.clientY - r.top;
    const wx = toWX(sx), wy = toWY(sy);
    cam.scale = Math.max(4, Math.min(2000, cam.scale * Math.exp(-e.deltaY * 0.0016)));
    cam.cx = wx - (sx - width / 2) / cam.scale; cam.cy = wy + (sy - height / 2) / cam.scale;
    scheduleDraw();
  }, { passive: false });

  canvas.addEventListener("click", async (e) => {
    if (moved) return;
    const r = canvas.getBoundingClientRect(), wx = toWX(e.clientX - r.left), wy = toWY(e.clientY - r.top);
    let best = -1, bestD2 = (14 / cam.scale) ** 2;
    for (let i = 0; i < n; i++) {
      if (selectedTopic !== null && map.topic[i] !== selectedTopic) continue;
      const d2 = (map.x[i] - wx) ** 2 + (map.y[i] - wy) ** 2;
      if (d2 < bestD2) { bestD2 = d2; best = i; }
    }
    if (best < 0) { activePointIdx = -1; inspector.hidden = true; scheduleDraw(); return; }
    activePointIdx = best; scheduleDraw();
    inspector.hidden = false;
    inspector.innerHTML = `<div style="color:var(--muted);font-size:12.5px">Loading…</div>`;
    try {
      const p = await getJSON(`/api/papers/${encodeURIComponent(map.ids[best])}${runQuery()}`);
      inspector.innerHTML = `
        <div class="map-inspector-head">
          <a class="paper-title" href="https://arxiv.org/abs/${encodeURIComponent(p.arxiv_id)}" target="_blank" rel="noopener">${esc(p.title)}</a>
          <button class="map-inspector-close" id="insp-close">×</button>
        </div>
        <div class="paper-meta" style="margin-top:8px">
          <span>${esc(p.published_at || "—")}</span><span class="mono-tag">${esc(p.arxiv_id)}</span><span class="cat-tag">${esc(p.primary_category)}</span>
          ${p.citation_count ? `<span class="cite-pill">${fmtInt(p.citation_count)} cites</span>` : ""}
          ${p.topic_id !== null ? `<a class="pill accent-pill" href="#/topic/${p.topic_id}">${esc(p.topic_name)}</a>` : ""}
        </div>
        <p class="paper-abstract" style="margin-top:8px;-webkit-line-clamp:4">${esc(p.abstract)}</p>`;
      document.getElementById("insp-close").addEventListener("click", () => { activePointIdx = -1; inspector.hidden = true; scheduleDraw(); });
    } catch { inspector.innerHTML = `<div style="color:var(--muted)">Could not load paper.</div>`; }
  });

  document.getElementById("map-reset").addEventListener("click", () => { fitCamera(); scheduleDraw(); });
  const resize = () => {
    const r = canvas.getBoundingClientRect();
    dpr = Math.min(window.devicePixelRatio || 1, 2); width = r.width; height = r.height;
    canvas.width = Math.round(width * dpr); canvas.height = Math.round(height * dpr);
    if (baseScale === 1) {
      fitCamera();
      if (selectedTopic !== null && centroidById.has(selectedTopic)) {
        const c = centroidById.get(selectedTopic);
        cam.cx = c.x; cam.cy = c.y; cam.scale = baseScale * 2.5;
      }
    }
    draw();
  };
  const ro = new ResizeObserver(resize); ro.observe(canvas); resize();
  return () => { window.removeEventListener("mousemove", onMove); window.removeEventListener("mouseup", onUp); ro.disconnect(); if (rafId) cancelAnimationFrame(rafId); };
}
