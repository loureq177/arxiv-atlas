import { bindAbstractToggle, esc, fmtInt, getJSON, renderPaperCard, runQuery } from "./api.js";

export async function renderSearch(appEl, query) {
  if (!query) {
    appEl.innerHTML = `<div class="empty-state"><h2>Search</h2><p>Type a topic, keyword, or research idea above to find matching topics and semantically similar papers.</p></div>`;
    return;
  }

  appEl.innerHTML = `<div class="empty-state"><p>Searching for “${esc(query)}”…</p></div>`;
  const data = await getJSON(`/api/search?q=${encodeURIComponent(query)}&k=25${runQuery("&")}`);

  const topicsBlock = data.topics.length
    ? `
      <div class="section-bar"><h2 class="section-label">Matching topics (${data.topics.length})</h2></div>
      <div class="topic-match-grid">
        ${data.topics
          .map(
            (t) => `
            <a class="topic-match-card" href="#/topic/${t.topic_id}">
              <div class="topic-name">${esc(t.name)}</div>
              <div class="topic-keywords">${fmtInt(t.total_papers)} papers · ${esc((t.keywords || []).slice(0, 4).join(" · "))}</div>
            </a>`
          )
          .join("")}
      </div>`
    : "";

  appEl.innerHTML = `
    <div class="back-row"><a href="#/" class="btn">← Topics</a></div>
    <div class="page-head">
      <div>
        <h1 class="page-title">Results for “${esc(data.query)}”</h1>
        <p class="page-meta">${data.topics.length} matching topics · ${data.hits.length} closest papers by semantic similarity</p>
      </div>
    </div>
    ${topicsBlock}
    <div class="section-bar"><h2 class="section-label">Papers by meaning</h2></div>
    ${
      data.hits.length
        ? `<div class="paper-list" id="search-list">${data.hits.map((h) => renderPaperCard(h, true)).join("")}</div>`
        : `<div class="empty-state"><p>No embedded papers found.</p></div>`
    }`;

  const listEl = document.getElementById("search-list");
  if (listEl) bindAbstractToggle(listEl);
}
