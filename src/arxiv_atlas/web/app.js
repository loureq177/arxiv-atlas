import { esc, state } from "./api.js";
import { renderDomains } from "./domains.js";
import { renderMap } from "./map.js";
import { renderSearch } from "./search.js";
import { renderOverview, renderTopicDetail } from "./topics.js";

const appEl = document.getElementById("app");
const searchForm = document.getElementById("search-form");
const searchInput = document.getElementById("search-input");
const runSwitcher = document.getElementById("run-switcher");
const navTabs = document.querySelectorAll(".nav-tab");

let cleanupView = null;

document.addEventListener("keydown", (e) => {
  const active = document.activeElement;
  const inInput = active && (active.tagName === "INPUT" || active.tagName === "TEXTAREA" || active.tagName === "SELECT");
  if (e.key === "/" && !inInput) {
    e.preventDefault();
    searchInput.focus();
    searchInput.select();
  } else if (e.key === "Escape" && active === searchInput) {
    searchInput.blur();
  }
});

searchForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const q = searchInput.value.trim();
  if (q) location.hash = `#/search?q=${encodeURIComponent(q)}`;
});

runSwitcher.addEventListener("change", () => {
  const val = Number(runSwitcher.value);
  if (val && val !== state.runId) switchRun(val);
});

function setActiveNav(name) {
  navTabs.forEach((tab) => tab.classList.toggle("active", tab.dataset.nav === name));
}

function syncSwitcher(runs, activeId) {
  state.runs = runs || [];
  if (activeId !== undefined && activeId !== null) state.runId = activeId;
  if (state.runs.length > 1) {
    runSwitcher.hidden = false;
    runSwitcher.innerHTML = state.runs
      .map((r) => `<option value="${r.id}" ${r.id === state.runId ? "selected" : ""}>${esc(r.name)}</option>`)
      .join("");
  } else {
    runSwitcher.hidden = true;
  }
}

function switchRun(newRunId, targetHash = null) {
  state.runId = newRunId;
  state.overview = null;
  state.overviewKey = null;
  state.trendYear = null;
  state.mapData = null;
  state.mapRunId = null;
  if (targetHash && location.hash !== targetHash) location.hash = targetHash;
  else route();
}

async function route() {
  if (cleanupView) {
    cleanupView();
    cleanupView = null;
  }
  const [path, queryStr] = (location.hash || "#/").slice(1).split("?");
  const params = new URLSearchParams(queryStr || "");
  appEl.classList.remove("map-mode");

  try {
    if (path === "/domains") {
      setActiveNav("domains");
      cleanupView = await renderDomains(appEl, syncSwitcher, switchRun);
    } else if (path === "/map") {
      setActiveNav("map");
      appEl.classList.add("map-mode");
      const raw = params.get("topic");
      cleanupView = await renderMap(appEl, raw !== null && raw !== "" ? Number(raw) : null);
    } else if (path === "/search") {
      setActiveNav("");
      const q = (params.get("q") || "").trim();
      searchInput.value = q;
      await renderSearch(appEl, q);
    } else if (/^\/topic\/\d+$/.test(path)) {
      setActiveNav("topics");
      await renderTopicDetail(appEl, Number(path.split("/")[2]));
    } else {
      setActiveNav("topics");
      await renderOverview(appEl, syncSwitcher);
    }
  } catch (err) {
    appEl.innerHTML = `<div class="empty-state"><h2>Could not load view</h2><p>${esc(String(err.message || err))}</p></div>`;
  }
}

window.addEventListener("hashchange", route);
route();
