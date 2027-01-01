const THEME_STORAGE_KEY = "pouribench-theme";

const state = {
  filteredPayload: null,
  allPayload: null,
  evalDefs: [],
  dataWarnings: [],
  view: "filtered",
  search: "",
  onlyFree: false,
  onlyRecommended: false,
  sortKey: "rank",
  sortDir: "asc",
};

const DEFAULT_SORT_DIR = {
  rank: "asc",
  model_name: "asc",
  hallucination_rate_percentage: "asc",
  accuracy_percentage: "desc",
  eval_time_per_task: "asc",
  evals_scored: "desc",
};

const summarySection = document.getElementById("summary-section");
const tableHeadRow = document.getElementById("table-head-row");
const tableBody = document.getElementById("table-body");
const statusBanner = document.getElementById("status-banner");
const updatedAtEl = document.getElementById("updated-at");
const tabFiltered = document.getElementById("tab-filtered");
const tabAll = document.getElementById("tab-all");
const searchInput = document.getElementById("search-input");
const filterFree = document.getElementById("filter-free");
const filterRecommended = document.getElementById("filter-recommended");
const themeToggleBtn = document.getElementById("theme-toggle");

function getSavedTheme() {
  try {
    const val = localStorage.getItem(THEME_STORAGE_KEY);
    return val === "dark" || val === "light" ? val : null;
  } catch (e) {
    return null;
  }
}

function getSystemTheme() {
  return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  if (themeToggleBtn) {
    themeToggleBtn.textContent = theme === "dark" ? "Light mode" : "Dark mode";
    themeToggleBtn.setAttribute("aria-pressed", String(theme === "dark"));
  }
}

function initTheme() {
  applyTheme(getSavedTheme() || getSystemTheme());

  if (window.matchMedia) {
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const onChange = (event) => {
      if (!getSavedTheme()) {
        applyTheme(event.matches ? "dark" : "light");
      }
    };
    if (typeof mq.addEventListener === "function") {
      mq.addEventListener("change", onChange);
    } else if (typeof mq.addListener === "function") {
      mq.addListener(onChange);
    }
  }

  if (themeToggleBtn) {
    themeToggleBtn.addEventListener("click", () => {
      const current = document.documentElement.dataset.theme === "dark" ? "dark" : "light";
      const next = current === "dark" ? "light" : "dark";
      try {
        localStorage.setItem(THEME_STORAGE_KEY, next);
      } catch (e) {}
      applyTheme(next);
    });
  }
}

function formatThreshold(value, decimals = 1) {
  return Number.isFinite(value) ? Number(value).toFixed(decimals) : "-";
}

function updateStatusBanner(extraMessage = "") {
  const parts = [];
  if (extraMessage) {
    parts.push(extraMessage);
  }
  const endpointWarnings = state.dataWarnings.filter((w) => w.startsWith("["));
  if (endpointWarnings.length > 0) {
    parts.push(`Source warnings (${endpointWarnings.length}): ${endpointWarnings.join(" | ")}`);
  }
  if (parts.length === 0) {
    statusBanner.textContent = "";
    statusBanner.classList.add("hidden");
    return;
  }
  statusBanner.textContent = parts.join(" - ");
  statusBanner.classList.remove("hidden");
}

function createSummaryCard(label, value, subtext, options = {}) {
  const card = document.createElement("div");
  card.className = options.primary ? "summary-card summary-card-primary" : "summary-card";

  const labelRow = document.createElement("div");
  labelRow.className = "summary-label-row";

  const labelEl = document.createElement("div");
  labelEl.className = "summary-label";
  labelEl.textContent = label;
  labelRow.appendChild(labelEl);

  if (options.tag) {
    const tagEl = document.createElement("span");
    tagEl.className = "primary-tag";
    tagEl.textContent = options.tag;
    labelRow.appendChild(tagEl);
  }

  const valueEl = document.createElement("div");
  valueEl.className = "summary-value";
  valueEl.textContent = value;

  card.appendChild(labelRow);
  card.appendChild(valueEl);

  if (subtext) {
    const subEl = document.createElement("div");
    subEl.className = "summary-sub";
    subEl.textContent = subtext;
    card.appendChild(subEl);
  }

  return card;
}

function createEvalChip(ev) {
  const chip = document.createElement("div");
  chip.className = "eval-chip";

  const top = document.createElement("div");
  top.className = "eval-chip-top";

  const nameEl = document.createElement("span");
  nameEl.className = "eval-chip-name";
  nameEl.title = ev.label;
  nameEl.textContent = ev.label;

  const valEl = document.createElement("span");
  valEl.className = "eval-chip-val";
  if (Number.isFinite(ev.threshold)) {
    const op = ev.direction === "low" ? "<=" : ">=";
    valEl.textContent = `${op} ${formatThreshold(ev.threshold)}`;
  } else {
    valEl.textContent = "N/A";
  }

  top.appendChild(nameEl);
  top.appendChild(valEl);
  chip.appendChild(top);

  const subEl = document.createElement("div");
  subEl.className = "eval-chip-sub";
  if (Number.isFinite(ev.threshold)) {
    subEl.textContent = `q=${ev.quantile} · ${ev.matched_count ?? 0} models`;
  } else {
    subEl.textContent = `status: ${ev.status || "missing"}`;
  }
  chip.appendChild(subEl);

  return chip;
}

function renderHeaderRow() {
  tableHeadRow.replaceChildren();

  const fixedColumns = [
    { key: "rank", label: "Rank", className: "sortable num" },
    { key: "model_name", label: "Model", className: "sortable" },
    { key: "hallucination_rate_percentage", label: "Hallucination Rate (%)", className: "sortable num" },
    { key: "accuracy_percentage", label: "Right Response (%)", className: "sortable num" },
    { key: "eval_time_per_task", label: "Eval Time (s)", className: "sortable num" },
    { key: "evals_scored", label: "Scored", className: "sortable num" },
  ];

  for (const col of fixedColumns) {
    const th = document.createElement("th");
    th.dataset.sort = col.key;
    th.className = col.className;
    th.textContent = col.label;
    tableHeadRow.appendChild(th);
  }

  for (const ev of state.evalDefs) {
    const th = document.createElement("th");
    th.dataset.sort = `eval:${ev.key}`;
    th.className = "sortable num";
    th.textContent = ev.label;
    tableHeadRow.appendChild(th);
  }

  const statusTh = document.createElement("th");
  statusTh.id = "status-col-header";
  statusTh.textContent = "Status";
  if (state.view !== "all") {
    statusTh.classList.add("hidden");
  }
  tableHeadRow.appendChild(statusTh);
}

function renderSummary(metadata) {
  summarySection.replaceChildren();
  if (!metadata) return;

  const counts = metadata.counts || {};
  const thresholds = metadata.computed_thresholds || {};
  const quantiles = metadata.quantiles || {};

  const coreRow = document.createElement("div");
  coreRow.className = "summary-core";

  coreRow.appendChild(
    createSummaryCard(
      "Models Passing",
      `${counts.filtered_total ?? 0} / ${counts.valid_total ?? 0}`,
      `${counts.excluded_total ?? 0} excluded · ${counts.recommended_filtered ?? 0} rec · ${counts.free_filtered ?? 0} free`
    )
  );
  coreRow.appendChild(
    createSummaryCard(
      "Max Hallucination Rate",
      `<= ${formatThreshold(thresholds.max_hallucination_rate_percentage)}%`,
      `Quantile: ${quantiles.max_hallucination_rate_quantile ?? "-"}`,
      { primary: true, tag: "Primary" }
    )
  );
  coreRow.appendChild(
    createSummaryCard(
      "Min Right Response",
      `>= ${formatThreshold(thresholds.min_accuracy_percentage)}%`,
      `Quantile: ${quantiles.min_accuracy_quantile ?? "-"}`
    )
  );
  coreRow.appendChild(
    createSummaryCard(
      "Max Eval Time",
      `<= ${formatThreshold(thresholds.max_eval_time_per_task_seconds)}s`,
      `Quantile: ${quantiles.max_eval_time_quantile ?? "-"}`
    )
  );

  summarySection.appendChild(coreRow);

  if (state.evalDefs.length > 0) {
    const evalsPanel = document.createElement("div");
    evalsPanel.className = "evals-panel";

    const panelHeader = document.createElement("div");
    panelHeader.className = "evals-panel-header";

    const panelTitle = document.createElement("span");
    panelTitle.className = "evals-panel-title";
    panelTitle.textContent = "Benchmark Eval Cutoffs";

    const panelMeta = document.createElement("span");
    panelMeta.className = "evals-panel-meta";
    const activeCount = counts.evals_active ?? state.evalDefs.length;
    const metaParts = [`${activeCount} active`];
    if (Number.isFinite(metadata.max_failed_evals) && metadata.max_failed_evals > 0) {
      const noun = metadata.max_failed_evals === 1 ? "eval miss" : "eval misses";
      metaParts.push(`up to ${metadata.max_failed_evals} ${noun} forgiven`);
    }
    panelMeta.textContent = metaParts.join(" · ");

    panelHeader.appendChild(panelTitle);
    panelHeader.appendChild(panelMeta);
    evalsPanel.appendChild(panelHeader);

    const evalsGrid = document.createElement("div");
    evalsGrid.className = "evals-grid";
    for (const ev of state.evalDefs) {
      evalsGrid.appendChild(createEvalChip(ev));
    }
    evalsPanel.appendChild(evalsGrid);
    summarySection.appendChild(evalsPanel);
  }

  if (metadata.updated_at_utc) {
    updatedAtEl.textContent = `Last updated: ${metadata.updated_at_utc}`;
  }
}

function getRowSortValue(row, key) {
  if (key.startsWith("eval:")) {
    const evalKey = key.slice(5);
    return row.eval_scores ? row.eval_scores[evalKey] : null;
  }
  return row[key];
}

function compareRows(a, b, key, dir) {
  const factor = dir === "asc" ? 1 : -1;
  if (key === "model_name") {
    return a.model_name.localeCompare(b.model_name) * factor;
  }

  const valA = getRowSortValue(a, key);
  const valB = getRowSortValue(b, key);
  const validA = Number.isFinite(valA);
  const validB = Number.isFinite(valB);

  if (!validA && !validB) return a.rank - b.rank;
  if (!validA) return 1;
  if (!validB) return -1;

  const diff = (valA - valB) * factor;
  if (diff !== 0) return diff;
  return a.rank - b.rank;
}

function updateSortIndicators() {
  for (const th of tableHeadRow.querySelectorAll("th[data-sort]")) {
    th.classList.remove("sort-asc", "sort-desc");
    if (th.dataset.sort === state.sortKey) {
      th.classList.add(state.sortDir === "asc" ? "sort-asc" : "sort-desc");
    }
  }
}

function createBadge(text, className) {
  const span = document.createElement("span");
  span.className = `badge ${className}`;
  span.textContent = text;
  return span;
}

function renderTable() {
  const payload = state.view === "filtered" ? state.filteredPayload : state.allPayload;
  if (!payload || !Array.isArray(payload.models)) {
    tableBody.replaceChildren();
    return;
  }

  const isAllView = state.view === "all";
  const statusColHeader = document.getElementById("status-col-header");
  if (statusColHeader) {
    statusColHeader.classList.toggle("hidden", !isAllView);
  }

  const query = state.search.trim().toLowerCase();
  const visible = payload.models
    .filter((row) => {
      if (state.onlyRecommended && !row.is_recommended) return false;
      if (state.onlyFree && !row.is_free) return false;
      if (query) {
        const nameMatch = row.model_name.toLowerCase().includes(query);
        const slugMatch = (row.slug || "").toLowerCase().includes(query);
        if (!nameMatch && !slugMatch) return false;
      }
      return true;
    })
    .sort((a, b) => compareRows(a, b, state.sortKey, state.sortDir));

  updateSortIndicators();
  tableBody.replaceChildren();

  if (visible.length === 0) {
    updateStatusBanner("No models match your current filters.");
    return;
  }
  updateStatusBanner();

  for (const row of visible) {
    const tr = document.createElement("tr");
    if (isAllView && !row.passes_all) {
      tr.classList.add("row-failed");
    } else if (row.highlight === "recommended") {
      tr.classList.add("row-recommended");
    } else if (row.highlight === "free") {
      tr.classList.add("row-free");
    }

    const rankTd = document.createElement("td");
    rankTd.className = "num";
    rankTd.textContent = String(row.rank);
    tr.appendChild(rankTd);

    const modelTd = document.createElement("td");
    const modelWrap = document.createElement("div");
    modelWrap.className = "model-cell";

    const nameSpan = document.createElement("span");
    nameSpan.className = "model-name";
    nameSpan.textContent = row.model_name;
    modelWrap.appendChild(nameSpan);

    if (row.is_recommended) {
      modelWrap.appendChild(createBadge("Recommended", "badge-recommended"));
    } else if (row.is_free) {
      modelWrap.appendChild(createBadge("Free", "badge-free"));
    }

    modelTd.appendChild(modelWrap);
    tr.appendChild(modelTd);

    for (const metricKey of [
      "hallucination_rate_percentage",
      "accuracy_percentage",
      "eval_time_per_task",
    ]) {
      const td = document.createElement("td");
      td.className = "num";
      td.textContent = Number.isFinite(row[metricKey]) ? Number(row[metricKey]).toFixed(2) : "-";
      tr.appendChild(td);
    }

    const scoredTd = document.createElement("td");
    scoredTd.className = "num";
    scoredTd.textContent = `${row.evals_scored ?? 0}/${row.evals_available ?? 0}`;
    tr.appendChild(scoredTd);

    for (const ev of state.evalDefs) {
      const td = document.createElement("td");
      td.className = "num";
      const val = row.eval_scores ? row.eval_scores[ev.key] : null;
      td.textContent = Number.isFinite(val) ? Number(val).toFixed(2) : "-";
      tr.appendChild(td);
    }

    if (isAllView) {
      const statusTd = document.createElement("td");
      if (row.passes_all) {
        const forgiven = Array.isArray(row.failed_rules) ? row.failed_rules : [];
        if (forgiven.length > 0) {
          const span = document.createElement("span");
          span.className = "status-forgiven";
          span.textContent = `Pass (forgiven: ${forgiven.join(", ")})`;
          statusTd.appendChild(span);
        } else {
          statusTd.textContent = "Pass";
        }
      } else {
        const failedText = (row.failed_rules || []).join(", ");
        statusTd.appendChild(createBadge(`Failed: ${failedText}`, "badge-failed"));
      }
      tr.appendChild(statusTd);
    }

    tableBody.appendChild(tr);
  }
}

function setView(view) {
  state.view = view;
  const isFiltered = view === "filtered";
  tabFiltered.classList.toggle("active", isFiltered);
  tabAll.classList.toggle("active", !isFiltered);
  tabFiltered.setAttribute("aria-selected", String(isFiltered));
  tabAll.setAttribute("aria-selected", String(!isFiltered));
  renderTable();
}

tabFiltered.addEventListener("click", () => setView("filtered"));
tabAll.addEventListener("click", () => setView("all"));

searchInput.addEventListener("input", (event) => {
  state.search = event.target.value;
  renderTable();
});

filterFree.addEventListener("change", (event) => {
  state.onlyFree = event.target.checked;
  renderTable();
});

filterRecommended.addEventListener("change", (event) => {
  state.onlyRecommended = event.target.checked;
  renderTable();
});

tableHeadRow.addEventListener("click", (event) => {
  const th = event.target.closest("th[data-sort]");
  if (!th) return;
  const key = th.dataset.sort;
  if (state.sortKey === key) {
    state.sortDir = state.sortDir === "asc" ? "desc" : "asc";
  } else {
    state.sortKey = key;
    if (key.startsWith("eval:")) {
      const ev = state.evalDefs.find((e) => `eval:${e.key}` === key);
      state.sortDir = ev && ev.direction === "low" ? "asc" : "desc";
    } else {
      state.sortDir = DEFAULT_SORT_DIR[key] || "asc";
    }
  }
  renderTable();
});

async function init() {
  initTheme();
  updateStatusBanner("Loading PouriBench data...");
  try {
    const [filteredResp, allResp] = await Promise.all([
      fetch("./data/pouribench.json", { cache: "no-store" }),
      fetch("./data/all_models.json", { cache: "no-store" }),
    ]);

    if (!filteredResp.ok || !allResp.ok) {
      updateStatusBanner(
        "Leaderboard data has not been generated yet. Run the Update PouriBench GitHub Action to populate docs/data/."
      );
      return;
    }

    state.filteredPayload = await filteredResp.json();
    state.allPayload = await allResp.json();
    const metadata = state.filteredPayload.metadata || {};
    state.evalDefs = Array.isArray(metadata.eval_definitions) ? metadata.eval_definitions : [];
    state.dataWarnings = Array.isArray(metadata.warnings) ? metadata.warnings : [];

    renderHeaderRow();
    renderSummary(metadata);
    renderTable();
  } catch (err) {
    updateStatusBanner(`Could not load leaderboard data: ${err.message}`);
  }
}

init();
