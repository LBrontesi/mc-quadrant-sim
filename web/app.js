"use strict";

import { postJSON, savedJob, resumeJob, retryJob, cancelJob, detachJob, forgetJob } from "./api-client.js";
import { setupDynamicExperience, refreshScenarioPreview, refreshAllocationPreview } from "./experience.js";

/* ---------- Constants ---------- */

const REGIME_ORDER = [
  "high_growth_low_inflation",
  "high_growth_high_inflation",
  "low_growth_high_inflation",
  "low_growth_low_inflation",
];

const REGIME_NAMES = {
  high_growth_low_inflation: "High growth / low inflation",
  high_growth_high_inflation: "High growth / high inflation",
  low_growth_high_inflation: "Low growth / high inflation",
  low_growth_low_inflation: "Low growth / low inflation",
};

const REGIME_COLORS = {
  high_growth_low_inflation: "#2f855a",
  high_growth_high_inflation: "#d97706",
  low_growth_high_inflation: "#c2410c",
  low_growth_low_inflation: "#3b82f6",
};

const DEFAULT_TICKERS = ["SPY", "IEF", "GLD", "DBC", "EFA", "VNQ", "TIP", "SHY"];
const SYNTHETIC_OPTIONS = [...DEFAULT_TICKERS, "DBMF", "KMLM", "TLT", "QQQ"];

const DEFAULT_WEIGHTS = {
  SPY: 40, IEF: 20, GLD: 10, DBC: 10, EFA: 10, VNQ: 5, TIP: 3, SHY: 2, DBMF: 5, KMLM: 5,
};

const DEFAULT_CORRELATIONS = {
  high_growth_low_inflation: -0.10,
  high_growth_high_inflation: 0.35,
  low_growth_high_inflation: 0.25,
  low_growth_low_inflation: -0.40,
};

const METRIC_FIELDS = [
  ["mean", "Mean terminal wealth"], ["p05", "P05"], ["p50", "Median"], ["p95", "P95"],
  ["annualized_return", "Annualized return"],
  ["annualized_volatility", "Annualized volatility"],
  ["effective_risk_free_rate", "Effective risk-free rate"],
  ["sharpe_ratio", "Sharpe ratio"], ["sortino_ratio", "Sortino"], ["calmar_ratio", "Calmar"],
  ["geometric_annualized_return", "CAGR"], ["probability_of_loss", "Probability of loss"],
  ["var_95", "VaR (95%)"], ["expected_shortfall_95", "Expected shortfall (95%)"],
  ["max_drawdown_worst", "Worst max drawdown"],
];

const FLOW_METRIC_FIELDS = [
  ["total_contributed", "Total contributions"],
  ["total_withdrawn", "Total withdrawals"],
  ["net_external_cash_flow", "Net external cash flow"],
  ["withdrawal_start_period", "First withdrawal month"],
  ["withdrawal_periods", "Withdrawal months"],
];
const GOAL_METRIC_FIELDS = [
  ["target_wealth", "Target wealth"],
  ["goal_success_probability", "Target success"],
  ["expected_goal_shortfall", "Expected shortfall to target"],
  ["risk_of_ruin", "Risk of ruin"],
  ["omega_ratio", "Omega ratio"],
  ["worst_rolling_return_p05", "P05 worst rolling return"],
  ["max_underwater_months_p95", "P95 time underwater"],
  ["recovery_months_p95", "P95 recovery time"],
];
const COST_METRIC_FIELDS = [
  ["leverage_multiple", "Leverage"], ["weighted_expense_ratio", "Weighted ETF fee"],
  ["annual_fee_drag", "Annual fee drag"], ["annual_financing_cost", "Annual financing cost"],
  ["effective_financing_rate", "Effective financing rate"], ["margin_calls", "Margin calls"],
  ["gross_terminal_wealth_median", "Median terminal wealth before tax"],
  ["after_tax_terminal_wealth_median", "Median terminal wealth after tax"],
  ["terminal_tax_drag_median", "Median terminal tax drag"],
  ["terminal_tax_drag_percent", "Median terminal tax drag (%)"],
  ["capital_gains_tax", "In-horizon disposal tax"], ["wealth_tax", "Stamp duty / IVAFE"],
  ["investment_income_tax", "Dividend / coupon tax"], ["foreign_withholding_tax", "Foreign withholding"],
  ["financial_transaction_tax", "Italian transaction tax"], ["stamp_duty", "Stamp duty"],
  ["ivafe", "IVAFE"], ["expired_losses", "Expired tax losses"],
  ["terminal_liquidation_tax", "Final liquidation tax"], ["taxes_paid", "Total taxes"],
  ["realized_gains", "Realized gains"], ["realized_losses", "Realized losses"],
  ["loss_carryforward", "Unused tax-loss base"], ["annual_wealth_tax_rate", "Annual wealth-tax rate"],
  ["tax_drag_cagr", "Annualized tax drag"], ["effective_tax_rate", "Effective tax rate"],
  ["wrapper_terminal_p05", "Allocation ETF terminal P05"],
  ["wrapper_terminal_median", "Allocation ETF terminal median"],
  ["wrapper_terminal_p95", "Allocation ETF terminal P95"],
  ["wrapper_advantage_median", "Allocation ETF median advantage"],
  ["wrapper_advantage_percent", "Allocation ETF advantage (%)"],
  ["wrapper_annual_drag_bps", "DIY annual tax drag (bps)"],
];

const PERCENT_METRICS = new Set([
  "annualized_return", "annualized_volatility", "cash_flow_adjusted_annualized_return",
  "cash_flow_adjusted_volatility", "geometric_annualized_return", "probability_of_loss",
  "effective_risk_free_rate", "effective_financing_rate",
  "annual_wealth_tax_rate", "terminal_tax_drag_percent", "tax_drag_cagr", "effective_tax_rate",
  "wrapper_advantage_percent",
  "max_drawdown_mean", "max_drawdown_p95", "max_drawdown_worst", "ulcer_index_mean", "ulcer_index_p95",
  "goal_success_probability", "risk_of_ruin", "unrecovered_at_horizon", "worst_rolling_return",
  "worst_rolling_return_p05", "median_worst_rolling_return",
]);
const CURRENCY_METRICS = new Set([
  "mean", "std", "p05", "p50", "p95", "var_95", "expected_shortfall_95", "periodic_contribution",
  "periodic_withdrawal", "total_contributed", "total_withdrawn", "net_external_cash_flow",
  "target_wealth", "expected_goal_shortfall",
  "capital_gains_tax", "wealth_tax", "investment_income_tax", "foreign_withholding_tax",
  "financial_transaction_tax", "stamp_duty", "ivafe", "expired_losses", "terminal_liquidation_tax", "taxes_paid",
  "managed_result_tax", "deferred_tax_payment",
  "realized_gains", "realized_losses", "loss_carryforward",
  "gross_terminal_wealth_median", "after_tax_terminal_wealth_median", "terminal_tax_drag_median",
  "wrapper_terminal_p05", "wrapper_terminal_median", "wrapper_terminal_p95", "wrapper_advantage_median",
]);

const state = {
  loadPayload: null,
  loadResult: null,
  selected: [],
  weights: {},
  results: null,
  diagnostics: null,
  lastSimPayload: null,
  labWeights: {},
  pairedResults: null,
  safeRateResults: null,
  pendingPortfolio: null,
  taxMetadata: {},
  decumulation: { phases: [], events: [], initialized: false },
};

/* ---------- Helpers ---------- */

const $ = (id) => document.getElementById(id); // Select a DOM element by id.

function fmt(value, digits = 2) { // Format a numeric value for display.
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "-";
  return Number(value).toFixed(digits);
}

function pct(value, digits = 1) { // Format a decimal as a percentage.
  return fmt(value * 100, digits) + "%";
}

function quantileFromSorted(sorted, probability) { // Interpolate a quantile from sorted values.
  if (!sorted.length) return 0;
  const position = Math.max(0, Math.min(sorted.length - 1, probability * (sorted.length - 1)));
  const lower = Math.floor(position);
  const upper = Math.ceil(position);
  const weight = position - lower;
  return sorted[lower] * (1 - weight) + sorted[upper] * weight;
}

function sampleQuantile(values, probability) { // Compute a quantile from an unsorted sample.
  return quantileFromSorted([...values].sort((a, b) => a - b), probability);
}

function readFile(file) { // Read an uploaded file as text.
  return new Promise((resolve, reject) => {
    if (!file) return resolve(null);
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(new Error("Could not read uploaded file."));
    reader.readAsText(file);
  });
}

function setStatus(el, message, isError = false) { // Update status text and error styling.
  el.textContent = message || "";
  el.style.color = isError ? "var(--danger)" : "var(--muted)";
}

let overlayStartedAt = 0;
let overlayTimer = null;
let overlayReturnFocus = null;

function showOverlay(message, stage = "Preparing data and model inputs") { // Show the simulation progress overlay.
  if ($("overlay").classList.contains("hidden")) overlayReturnFocus = document.activeElement;
  $("job-actions").classList.add("hidden");
  $("job-progress").classList.add("hidden");
  $("overlay-text").textContent = message || "Working...";
  $("overlay-stage").textContent = stage;
  overlayStartedAt = performance.now();
  const updateElapsed = () => { // Update elapsed.
    const seconds = Math.max(0, Math.round((performance.now() - overlayStartedAt) / 1000));
    $("overlay-elapsed").textContent = `${seconds}s elapsed`;
  };
  updateElapsed();
  clearInterval(overlayTimer);
  overlayTimer = setInterval(updateElapsed, 1000);
  $("overlay").classList.remove("hidden");
  $("overlay").focus();
}

function hideOverlay() { // Hide the simulation progress overlay.
  clearInterval(overlayTimer);
  overlayTimer = null;
  $("overlay").classList.add("hidden");
  overlayReturnFocus?.focus?.();
  refreshJobRecovery();
}

function jobContext(kind) {
  saveControls();
  return { kind, snapshot: { ...JSON.parse(localStorage.getItem("mcq-controls") || "{}"), selected: selectedTickers(), weights: gatherWeights() } };
}

function refreshJobRecovery() {
  const job = savedJob();
  $("job-recovery").classList.toggle("hidden", !job);
  if (!job) return;
  const stopped = ["failed", "interrupted", "cancelled"].includes(job.status);
  $("job-recovery-message").textContent = stopped ? "The saved analysis stopped. You can retry its original inputs."
    : job.delivered ? "Your last completed analysis is saved." : "An analysis is saved on the server. Reconnect to check its progress.";
  $("job-reconnect").textContent = job.delivered ? "Restore results" : "Reconnect";
  $("job-retry").classList.toggle("hidden", !stopped);
  $("job-dismiss").classList.toggle("hidden", !stopped && !job.delivered);
}

function handleJobProgress({ detail }) {
  if (detail.storageUnavailable) {
    notify("Browser storage is unavailable. Keep this tab open to retrieve the result.", "error");
  } else if (detail.disconnected) {
    $("overlay-stage").textContent = detail.message;
    $("job-progress").removeAttribute("value");
  } else if (detail.job) {
    const job = detail.job;
    const progress = job.progress || {};
    const stopping = job.status === "cancelling";
    $("job-actions").classList.remove("hidden");
    $("job-detach").disabled = job.status === "submitting";
    $("job-cancel").disabled = stopping || ["completed", "failed", "cancelled", "interrupted", "submitting"].includes(job.status);
    $("job-cancel").textContent = stopping ? "Stopping…" : "Cancel analysis";
    $("overlay-stage").textContent = stopping ? "Cancellation requested. Waiting for the current calculation step to finish."
      : `${progress.stage || job.status}${progress.total ? ` · ${Number(progress.completed || 0).toLocaleString()} / ${Number(progress.total).toLocaleString()}` : ""}`;
    $("job-progress").classList.remove("hidden");
    if (progress.total && !stopping) {
      $("job-progress").max = progress.total;
      $("job-progress").value = progress.completed || 0;
    } else $("job-progress").removeAttribute("value");
    if (job.created_at) overlayStartedAt = performance.now() - Math.max(0, Date.now() - job.created_at * 1000);
  }
  refreshJobRecovery();
}

async function recoverAnalysis(retry = false) {
  const saved = savedJob();
  if (!saved) return;
  showOverlay(retry ? "Retrying analysis..." : "Recovering analysis...");
  try {
    const envelope = await (retry ? retryJob() : resumeJob(saved));
    const { payload, result: data, job } = envelope;
    if (job.operation === "wealth") {
      downloadCSV("wealth_paths_sample.csv", data.csv);
    } else if (job.operation === "rebalance") {
      renderRebalancingSensitivity(data.rows, data.currency);
      switchTab("tab-lab");
    } else {
      if (saved.context?.snapshot) applyControlSnapshot(saved.context.snapshot);
      if (payload.source === "csv") {
        for (const [control, key] of [["csv-prices", "csv_prices"], ["csv-macro", "csv_macro"]]) {
          const transfer = new DataTransfer();
          transfer.items.add(new File([payload[key]], `${key}.csv`, { type: "text/csv" }));
          $(control).files = transfer.files;
        }
        $("csv-enabled").checked = true;
      }
      renderDecumulationEditor();
      syncDataSourceUI();
      toggleSourceGroups();
      const tickers = payload.selected_tickers || Object.keys(payload.weights || {});
      state.loadResult = { tickers, presets: [] };
      renderTickerChecklist(tickers, tickers);
      state.weights = { ...payload.weights };
      state.pendingPortfolio = null;
      renderWeightEditor();
      state.loadPayload = gatherLoadPayload();
      await fillCsvPayload(state.loadPayload);
      state.lastSimPayload = payload;
      if (job.operation === "safe-rate") {
        state.safeRateResults = data;
        renderRetirement(data.retirement, payload.base_currency);
        switchTab("tab-retirement");
      } else {
        state.results = data;
        renderResults(data);
        switchTab("tab-growth");
      }
      updateGuide();
    }
    setStatus($("run-message"), "Saved analysis recovered.");
    notify("Saved analysis recovered", "success");
  } catch (error) {
    if (error.status === 404) forgetJob();
    setStatus($("run-message"), error.message, true);
  } finally {
    hideOverlay();
    updateRunAvailability();
  }
}

function notify(message, type = "info") { // Display a transient toast notification.
  const box = $("toast-container");
  const el = document.createElement("div");
  el.className = `toast toast-${type}`;
  el.textContent = message;
  box.appendChild(el);
  requestAnimationFrame(() => el.classList.add("show"));
  setTimeout(() => {
    el.classList.remove("show");
    setTimeout(() => el.remove(), 350);
  }, 4200);
}

function formatMetricValue(key, value, currency = "USD") { // Format metric value for display.
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return "-";
  const numeric = Number(value);
  if (key === "leverage_multiple") return `${numeric.toFixed(1)}x`;
  if (key === "margin_calls") return Math.round(numeric).toLocaleString();
  if (key === "withdrawal_start_period") return `Month ${Math.round(numeric)}`;
  if (key === "withdrawal_periods") return `${Math.round(numeric)} mo`;
  if (key.includes("_months")) return `${numeric.toFixed(1)} mo`;
  if (key === "wrapper_annual_drag_bps") return `${numeric.toFixed(1)} bps`;
  if (PERCENT_METRICS.has(key)) return `${(numeric * 100).toFixed(2)}%`;
  if (CURRENCY_METRICS.has(key)) return `${currency} ${numeric.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  return numeric.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

function compactCurrency(value, currency = "USD") { // Format compact currency for display.
  try {
    return new Intl.NumberFormat(undefined, {
      style: "currency",
      currency,
      notation: "compact",
      maximumFractionDigits: 1,
    }).format(value);
  } catch {
    return `${currency} ${Number(value).toLocaleString(undefined, { maximumFractionDigits: 0 })}`;
  }
}

function formatCurrency(value, currency = "USD") { // Format currency for display.
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return "-";
  try {
    return new Intl.NumberFormat(undefined, {
      style: "currency",
      currency,
      maximumFractionDigits: 0,
    }).format(numeric);
  } catch {
    return `${currency} ${numeric.toLocaleString(undefined, { maximumFractionDigits: 0 })}`;
  }
}

function animateMetric(el, target, key, currency) { // Animate a metric from zero to its target.
  if (!Number.isFinite(Number(target))) {
    el.textContent = "-";
    return;
  }
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    el.textContent = formatMetricValue(key, target, currency);
    return;
  }
  const start = performance.now();
  const duration = 750;
  function frame(now) { // Render one animation frame for a metric.
    const t = Math.min((now - start) / duration, 1);
    const eased = 1 - Math.pow(1 - t, 3);
    el.textContent = formatMetricValue(key, target * eased, currency);
    if (t < 1) requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

function defaultWeight(ticker) { // Return the default weight for a ticker.
  const base = ticker.endsWith("_SIM") ? ticker.slice(0, -4) : ticker.endsWith("SIM") ? ticker.slice(0, -3) : ticker;
  return DEFAULT_WEIGHTS[base] ?? 0;
}

function downloadCSV(filename, text) { // Download text as a CSV file.
  downloadFile(filename, text, "text/csv;charset=utf-8");
}

function downloadFile(filename, text, mime) { // Create a browser download for text content.
  const blob = new Blob([text], { type: mime });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(url);
}

function toCSV(columns, rows) { // Serialize table columns and rows as CSV.
  const escape = (value) => { // Escape one CSV field when needed.
    const text = value === null || value === undefined ? "" : String(value);
    return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
  };
  return [columns.join(","), ...rows.map((row) => row.map(escape).join(","))].join("\n");
}

function attachTooltip(container) { // Attach reusable tooltip behavior to a chart.
  let tip = container.querySelector(".tooltip");
  if (!tip) {
    tip = document.createElement("div");
    tip.className = "tooltip hidden";
    container.appendChild(tip);
  }
  const show = (x, y, html) => { // Show a chart tooltip at a pointer position.
    tip.innerHTML = html;
    const maxX = container.clientWidth - 40;
    const left = Math.min(Math.max(x, 60), Math.max(maxX, 60));
    tip.style.left = left + "px";
    tip.style.top = Math.max(y, 8) + "px";
    tip.classList.remove("hidden");
  };
  const hide = () => tip.classList.add("hidden"); // Hide the chart tooltip.
  return { show, hide };
}

function setupExperience() { // Initialize setup experience.
  const progress = $("scroll-progress-bar");
  let scrollFrame = 0;
  const updateScrollProgress = () => { // Update scroll progress.
    scrollFrame = 0;
    const available = Math.max(document.documentElement.scrollHeight - window.innerHeight, 1);
    progress.style.transform = `scaleX(${Math.min(Math.max(window.scrollY / available, 0), 1)})`;
  };
  window.addEventListener("scroll", () => {
    if (!scrollFrame) scrollFrame = requestAnimationFrame(updateScrollProgress);
  }, { passive: true });
  updateScrollProgress();

  // Keep sticky navigation clear of the run bar even when status messages wrap.
  const updateStickyOffsets = () => {
    const headerHeight = document.querySelector(".app-header").offsetHeight;
    const actionHeight = document.querySelector(".action-bar").offsetHeight;
    document.documentElement.style.setProperty("--header-height", `${headerHeight}px`);
    document.documentElement.style.setProperty("--results-top", `${headerHeight + actionHeight + 22}px`);
  };
  const layoutObserver = new ResizeObserver(updateStickyOffsets);
  layoutObserver.observe(document.querySelector(".app-header"));
  layoutObserver.observe(document.querySelector(".action-bar"));
  updateStickyOffsets();

  document.querySelectorAll("details").forEach((details) => details.addEventListener("toggle", () => {
    if (!details.open) return;
    details.classList.remove("details-flash");
    requestAnimationFrame(() => details.classList.add("details-flash"));
  }));

  document.querySelectorAll(".site-nav [data-tab-target]").forEach((link) => link.addEventListener("click", () => {
    switchTab(link.dataset.tabTarget);
  }));

  const updateHeroPaths = () => { // Update hero paths.
    $("hero-path-count").textContent = Math.max(0, Number($("paths").value) || 0).toLocaleString();
  };
  $("paths").addEventListener("input", updateHeroPaths);
  updateHeroPaths();
}

/* ---------- SVG charts ---------- */

const SVG_NS = "http://www.w3.org/2000/svg";
const MARGIN = { top: 12, right: 12, bottom: 26, left: 46 };

function svgElement(parent, tag, attributes = {}) {
  const element = document.createElementNS(SVG_NS, tag);
  Object.entries(attributes).forEach(([name, value]) => element.setAttribute(name, value));
  parent?.appendChild(element);
  return element;
}

function createSvg(width, height) { // Create an SVG chart surface.
  return svgElement(null, "svg", {
    viewBox: `0 0 ${width} ${height}`,
    width: "100%",
    height,
    preserveAspectRatio: "xMidYMid meet",
  });
}

function svgText(parent, x, y, text, cls = "", anchor = "middle") { // Append a labeled SVG text element.
  const el = svgElement(parent, "text", { x, y, "text-anchor": anchor, class: cls });
  el.textContent = text;
  return el;
}

function drawAxes(svg, width, height, xTicks, yTicks, xLabel, yLabel) { // Draw chart axes, gridlines, and labels.
  const grid = svgElement(svg, "g");
  xTicks.forEach(([x, label]) => {
    svgElement(grid, "line", {
      x1: x, y1: MARGIN.top, x2: x, y2: MARGIN.top + height,
      stroke: "var(--grid)", "stroke-width": 1,
    });
    svgText(grid, x, MARGIN.top + height + 14, label, "chart-title");
  });
  yTicks.forEach(([y, label]) => {
    svgElement(grid, "line", {
      x1: MARGIN.left, y1: y, x2: MARGIN.left + width, y2: y,
      stroke: "var(--grid)", "stroke-width": 1,
    });
    svgText(grid, MARGIN.left - 6, y + 4, label, "chart-title", "end");
  });
  if (xLabel) svgText(grid, MARGIN.left + width / 2, MARGIN.top + height + 22, xLabel, "chart-title");
  if (yLabel) {
    const labelX = 10;
    const labelY = MARGIN.top + height / 2;
    const el = svgText(grid, labelX, labelY, yLabel, "chart-title");
    el.setAttribute("transform", `rotate(-90 ${labelX} ${labelY})`);
  }
}

function niceTicks(min, max, count = 5) { // Choose readable numeric chart ticks.
  const span = max - min || 1;
  const step = Math.pow(10, Math.floor(Math.log10(span / count)));
  const ticks = [];
  for (let value = Math.ceil(min / step) * step; value <= max + 1e-9; value += step) ticks.push(value);
  if (ticks.length > count * 2) return niceTicks(min, max, count - 1);
  return ticks.length ? ticks : [min];
}

function chartFrame(labels, min, max, options, {
  yLabel, yFormatter, uniqueCategoryTicks = false, crosshairOpacity = 0,
}) {
  const width = 560, height = 300;
  const plotW = width - MARGIN.left - MARGIN.right;
  const plotH = height - MARGIN.top - MARGIN.bottom;
  const numericX = Boolean(options.numericX) && labels.every((value) => Number.isFinite(Number(value)));
  const xMin = numericX ? Number(labels[0]) : 0;
  const xMax = numericX ? Number(labels.at(-1)) : labels.length - 1;
  const xScale = (index) => MARGIN.left + (
    ((numericX ? Number(labels[index]) : index) - xMin) / Math.max(xMax - xMin, 1)
  ) * plotW;
  const yScale = (value) => MARGIN.top + (1 - (value - min) / (max - min)) * plotH;
  const xFormatter = options.xFormatter || ((value) => String(value));
  const categoryTicks = niceTicks(0, labels.length - 1, 5).map(Math.round);
  const xTicks = numericX
    ? niceTicks(xMin, xMax, 5).map((value) => [
      MARGIN.left + ((value - xMin) / Math.max(xMax - xMin, 1)) * plotW,
      xFormatter(value),
    ])
    : (uniqueCategoryTicks ? [...new Set(categoryTicks)] : categoryTicks)
        .map((index) => [xScale(index), xFormatter(labels[index] ?? "")]);
  const yTicks = niceTicks(min, max, 5).map((value) => [yScale(value), yFormatter(value)]);
  const svg = createSvg(width, height);
  drawAxes(svg, plotW, plotH, xTicks, yTicks, options.xLabel || "Period", yLabel);
  const crosshair = svgElement(svg, "line", {
    y1: 0, y2: plotH, stroke: "var(--crosshair)", "stroke-dasharray": "4 4",
    opacity: crosshairOpacity,
  });

  return {
    xScale, yScale, xFormatter, svg, crosshair,
    pointer(event) {
      const rect = svg.getBoundingClientRect();
      return {
        x: (event.clientX - rect.left) * (width / rect.width),
        px: event.clientX - rect.left,
        py: event.clientY - rect.top,
      };
    },
    indexAt(x) {
      const ratio = (x - MARGIN.left) / plotW;
      if (!numericX) return Math.max(0, Math.min(labels.length - 1, Math.round(ratio * (labels.length - 1))));
      const target = xMin + ratio * (xMax - xMin);
      return labels.reduce((best, value, index) => (
        Math.abs(Number(value) - target) < Math.abs(Number(labels[best]) - target) ? index : best
      ), 0);
    },
  };
}

function bindChartTooltip(container, labels, options, frame, content) {
  const { svg, crosshair } = frame;
  const tooltip = attachTooltip(container);
  svg.addEventListener("mousemove", (event) => {
    const { x, px, py } = frame.pointer(event);
    const index = frame.indexAt(x);
    crosshair.setAttribute("x1", frame.xScale(index));
    crosshair.setAttribute("x2", frame.xScale(index));
    crosshair.setAttribute("opacity", "1");
    const title = options.tooltipTitle
      ? options.tooltipTitle(labels[index])
      : `${options.xLabel || "Period"} ${frame.xFormatter(labels[index])}`;
    tooltip.show(px, py, content(escapeHtml(title), index));
  });
  svg.addEventListener("mouseleave", () => { crosshair.setAttribute("opacity", "0"); tooltip.hide(); });
}

function lineChart(container, labels, series, options = {}) { // Draw a line chart with hover details.
  container.innerHTML = "";
  if (!labels.length || !series.length) {
    container.innerHTML = "<p class='status'>No values to chart.</p>";
    return;
  }
  let min = Infinity, max = -Infinity;
  series.forEach((s) => s.values.forEach((v) => { if (v < min) min = v; if (v > max) max = v; }));
  const pad = (max - min) * 0.08 || 1;
  min -= pad; max += pad;
  const yFormatter = options.yFormatter || ((value) => value.toFixed(0));
  const frame = chartFrame(labels, min, max, options, {
    yLabel: options.yLabel || "Wealth", yFormatter, crosshairOpacity: 0.5,
  });
  const { xScale, yScale, svg } = frame;
  series.forEach((s) => {
    const points = s.values.map((v, i) => `${xScale(i)},${yScale(v)}`).join(" ");
    svgElement(svg, "polyline", {
      points, fill: "none", stroke: s.color, "stroke-width": s.width || 2.2,
      "stroke-linejoin": "round", ...(s.dash && { "stroke-dasharray": s.dash }),
    });
  });
  container.appendChild(svg);
  const legend = document.createElement("div");
  series.forEach((s) => {
    const item = document.createElement("span");
    item.className = "legend-item";
    item.innerHTML = `<span class="legend-dot" style="background:${s.color}"></span>${s.name}`;
    legend.appendChild(item);
  });
  container.appendChild(legend);
  const valueFormatter = options.valueFormatter || ((value) => fmt(value));
  bindChartTooltip(container, labels, options, frame, (title, index) => {
    const lines = [`<b>${title}</b>`];
    series.forEach((s) => lines.push(`<span style="color:${s.color}">${s.name}:</span> ${escapeHtml(valueFormatter(s.values[index]))}`));
    return lines.join("<br>");
  });
}

function bandChart(container, labels, band, options = {}) { // Draw a percentile-band chart with hover details.
  container.innerHTML = "";
  if (!labels.length || !band.low?.length || !band.median?.length || !band.high?.length) {
    container.innerHTML = "<p class='status'>No values to chart.</p>";
    return;
  }
  const allValues = [...band.low, ...band.median, ...band.high].filter(Number.isFinite);
  let min = Math.min(...allValues), max = Math.max(...allValues);
  if (options.includeZero !== false) {
    min = Math.min(min, 0);
    max = Math.max(max, 0);
  }
  const pad = (max - min) * 0.08 || 0.01;
  min -= pad;
  max += pad;
  const yFormatter = options.yFormatter || ((value) => value.toFixed(2));
  const frame = chartFrame(labels, min, max, options, {
    yLabel: options.yLabel || "Value", yFormatter, uniqueCategoryTicks: true,
  });
  const { xScale, yScale, svg } = frame;

  const upper = band.high.map((value, index) => `${xScale(index)},${yScale(value)}`);
  const lower = band.low.map((value, index) => `${xScale(index)},${yScale(value)}`).reverse();
  svgElement(svg, "polygon", {
    points: [...upper, ...lower].join(" "), fill: band.color || "#b8d0d6", opacity: 0.16,
  });
  [
    { values: band.low, opacity: "0.48", width: "1.2" },
    { values: band.high, opacity: "0.48", width: "1.2" },
    { values: band.median, opacity: "1", width: "2.4" },
  ].forEach((series) => {
    svgElement(svg, "polyline", {
      points: series.values.map((value, index) => `${xScale(index)},${yScale(value)}`).join(" "),
      fill: "none", stroke: band.color || "#b8d0d6", "stroke-width": series.width,
      opacity: series.opacity, "stroke-linejoin": "round",
    });
  });
  container.appendChild(svg);

  const legend = document.createElement("div");
  legend.className = "legend";
  const labelsForBand = options.bandLabels || ["P05", "Median", "P95"];
  legend.innerHTML = `<span class="legend-item"><span class="legend-band" style="background:${band.color || "#b8d0d6"}"></span>${escapeHtml(labelsForBand[0])}–${escapeHtml(labelsForBand[2])}</span><span class="legend-item"><span class="legend-line" style="background:${band.color || "#b8d0d6"}"></span>${escapeHtml(labelsForBand[1])}</span>`;
  container.appendChild(legend);

  const valueFormatter = options.valueFormatter || yFormatter;
  bindChartTooltip(container, labels, options, frame, (title, index) => (
    `<b>${title}</b><br>${escapeHtml(labelsForBand[0])}: ${escapeHtml(valueFormatter(band.low[index]))}<br>${escapeHtml(labelsForBand[1])}: ${escapeHtml(valueFormatter(band.median[index]))}<br>${escapeHtml(labelsForBand[2])}: ${escapeHtml(valueFormatter(band.high[index]))}`
  ));
}

function barChart(container, items, options = {}) { // Draw a bar chart with hover details.
  container.innerHTML = "";
  const width = 560, height = 280;
  const plotW = width - MARGIN.left - MARGIN.right;
  const plotH = height - MARGIN.top - MARGIN.bottom;
  const values = items.map((item) => item.value);
  const max = Math.max(...values, options.min || 0) * 1.1 || 1;
  const svg = createSvg(width, height);
  const yTicks = niceTicks(0, max, 4).map((v) => [MARGIN.top + (1 - v / max) * plotH, v.toFixed(2)]);
  drawAxes(svg, plotW, plotH, [], yTicks, "", options.yLabel || "");
  const slot = plotW / items.length;
  const tooltip = attachTooltip(container);
  items.forEach((item, index) => {
    const barW = slot * 0.62;
    const x = MARGIN.left + index * slot + (slot - barW) / 2;
    const y = MARGIN.top + (1 - item.value / max) * plotH;
    const rect = svgElement(svg, "rect", {
      x, y, width: barW, height: Math.max(plotH - (y - MARGIN.top), 0),
      fill: item.color || "#3b82f6", rx: 3,
    });
    rect.style.transition = "opacity 0.15s";
    rect.addEventListener("mouseenter", () => {
      rect.setAttribute("opacity", "0.8");
      tooltip.show(x + barW / 2, y, `<b>${escapeHtml(item.label)}</b><br>${item.value.toFixed(options.digits ?? 2)}`);
    });
    rect.addEventListener("mouseleave", () => { rect.setAttribute("opacity", "1"); tooltip.hide(); });
    svgText(svg, x + barW / 2, Math.max(y - 4, 10), item.value.toFixed(options.digits ?? 2), "chart-title");
    const label = item.label;
    const labelEl = svgText(svg, x + barW / 2, height - 8, label.length > 16 ? label.slice(0, 15) + "..." : label, "chart-title");
    labelEl.setAttribute("transform", `rotate(-18 ${x + barW / 2} ${height - 8})`);
  });
  container.appendChild(svg);
}

function heatmap(container, labels, values, domain, title) { // Draw a correlation-style heatmap.
  container.innerHTML = "";
  const n = labels.length;
  const width = 460, height = 460;
  const size = Math.min((width - 60) / n, (height - 60) / n);
  const svg = createSvg(width, height);
  const x0 = 56, y0 = 10;
  const colorFor = (value) => { // Handle color for.
    const t = (value - domain[0]) / (domain[1] - domain[0]);
    if (t <= 0.5) {
      const k = t / 0.5;
      const r = Math.round(37 + k * (59 - 37));
      const g = Math.round(99 + k * (130 - 99));
      const b = Math.round(235 + k * (219 - 235));
      return `rgb(${r},${g},${b})`;
    }
    const k = (t - 0.5) / 0.5;
    const r = Math.round(59 + k * (194 - 59));
    const g = Math.round(130 + k * (65 - 130));
    const b = Math.round(219 + k * (12 - 219));
    return `rgb(${r},${g},${b})`;
  };
  const tooltip = attachTooltip(container);
  labels.forEach((rowLabel, row) => {
    svgText(svg, x0 - 8, y0 + row * size + size / 2 + 4, rowLabel.length > 16 ? rowLabel.slice(0, 15) + "..." : rowLabel, "chart-title", "end");
    labels.forEach((colLabel, col) => {
      const value = values[row][col];
      const rect = svgElement(svg, "rect", {
        x: x0 + col * size, y: y0 + row * size,
        width: size - 2, height: size - 2, rx: 2, fill: colorFor(value),
      });
      rect.style.cursor = "default";
      rect.addEventListener("mouseenter", () => {
        rect.setAttribute("stroke", "#fff");
        rect.setAttribute("stroke-width", "1.5");
        tooltip.show(x0 + col * size + size / 2, y0 + row * size + 8, `<b>${escapeHtml(rowLabel)} → ${escapeHtml(colLabel)}</b><br>${value.toFixed(3)}`);
      });
      rect.addEventListener("mouseleave", () => { rect.removeAttribute("stroke"); tooltip.hide(); });
      svgText(svg, x0 + col * size + (size - 2) / 2, y0 + row * size + (size - 2) / 2 + 4, value.toFixed(2), "chart-title");
    });
    svgText(svg, x0 + row * size + (size - 2) / 2, height - 4, labels[row].length > 16 ? labels[row].slice(0, 15) + "..." : labels[row], "chart-title");
  });
  if (title) svgText(svg, width / 2, 6, title, "chart-title");
  container.appendChild(svg);
}

function scatterChart(container, points, xLabel, yLabel, legend = null, options = {}) { // Draw a scatter chart with optional legend entries.
  container.innerHTML = "";
  if (!points.length) {
    container.innerHTML = "<p class='status'>No drawdown episodes to chart.</p>";
    return;
  }
  const width = 560, height = 300;
  const plotW = width - MARGIN.left - MARGIN.right;
  const plotH = height - MARGIN.top - MARGIN.bottom;
  const xs = points.map((p) => p.x);
  const ys = points.map((p) => p.y);
  let xMin = Math.min(...xs), xMax = Math.max(...xs);
  let yMin = Math.min(...ys), yMax = Math.max(...ys);
  const xPad = (xMax - xMin) * 0.1 || 1;
  const yPad = (yMax - yMin) * 0.1 || 1;
  xMin -= xPad; xMax += xPad; yMin -= yPad; yMax += yPad;
  const xScale = (v) => MARGIN.left + ((v - xMin) / (xMax - xMin)) * plotW; // Handle x scale.
  const yScale = (v) => MARGIN.top + (1 - (v - yMin) / (yMax - yMin)) * plotH; // Handle y scale.
  const svg = createSvg(width, height);
  const xFormatter = options.xFormatter || ((value) => value.toFixed(1));
  const yFormatter = options.yFormatter || ((value) => value.toFixed(1));
  const xTicks = niceTicks(xMin, xMax, 5).map((v) => [xScale(v), xFormatter(v)]);
  const yTicks = niceTicks(yMin, yMax, 5).map((v) => [yScale(v), yFormatter(v)]);
  drawAxes(svg, plotW, plotH, xTicks, yTicks, xLabel, yLabel);
  const tooltip = attachTooltip(container);
  points.forEach((p) => {
    const circle = svgElement(svg, "circle", {
      cx: xScale(p.x), cy: yScale(p.y), r: 3.4, fill: p.color, opacity: 0.75,
    });
    circle.addEventListener("mouseenter", () => {
      circle.setAttribute("r", "5");
      circle.setAttribute("stroke", "#fff");
      circle.setAttribute("stroke-width", "1");
      const lines = p.label ? [`<b>${escapeHtml(p.label)}</b>`] : [];
      lines.push(`${xLabel}: ${escapeHtml(options.xValueFormatter ? options.xValueFormatter(p.x) : fmt(p.x, 2))}`);
      lines.push(`${yLabel}: ${escapeHtml(options.yValueFormatter ? options.yValueFormatter(p.y) : fmt(p.y, 2))}`);
      if (p.regime) lines.push(`<span style="color:${p.color}">${escapeHtml(p.regime)}</span>`);
      tooltip.show(xScale(p.x), yScale(p.y), lines.join("<br>"));
    });
    circle.addEventListener("mouseleave", () => {
      circle.setAttribute("r", "3.4");
      circle.removeAttribute("stroke");
      tooltip.hide();
    });
  });
  container.appendChild(svg);
  if (legend) {
    const box = document.createElement("div");
    box.className = "legend";
    legend.forEach((entry) => {
      const item = document.createElement("span");
      item.innerHTML = `<span class="legend-dot" style="background:${entry.color}"></span>${entry.label}`;
      box.appendChild(item);
    });
    container.appendChild(box);
  }
}

function histChart(container, values, bins = 45, label = "Terminal wealth", color = "#3b82f6") { // Draw a histogram of sampled values.
  container.innerHTML = "";
  let min = Infinity;
  let max = -Infinity;
  values.forEach((value) => {
    if (!Number.isFinite(value)) return;
    min = Math.min(min, value);
    max = Math.max(max, value);
  });
  if (!Number.isFinite(min) || !Number.isFinite(max)) {
    container.innerHTML = "<p class='status'>No finite values to chart.</p>";
    return;
  }
  const width = 560, height = 280;
  const plotW = width - MARGIN.left - MARGIN.right;
  const plotH = height - MARGIN.top - MARGIN.bottom;
  const span = max - min || 1;
  const counts = new Array(bins).fill(0);
  values.forEach((v) => {
    const index = Math.min(bins - 1, Math.floor(((v - min) / span) * bins));
    counts[index] += 1;
  });
  const peak = Math.max(...counts) || 1;
  const svg = createSvg(width, height);
  const yTicks = niceTicks(0, peak, 4).map((v) => [MARGIN.top + (1 - v / peak) * plotH, v.toFixed(0)]);
  drawAxes(svg, plotW, plotH, [], yTicks, label, "Paths");
  const slot = plotW / bins;
  const tooltip = attachTooltip(container);
  counts.forEach((count, index) => {
    const barW = slot * 0.9;
    const x = MARGIN.left + index * slot + (slot - barW) / 2;
    const y = MARGIN.top + (1 - count / peak) * plotH;
    const rect = svgElement(svg, "rect", {
      x, y, width: barW, height: plotH - (y - MARGIN.top), fill: color, opacity: 0.82,
    });
    const low = min + (index / bins) * span;
    const high = min + ((index + 1) / bins) * span;
    rect.addEventListener("mouseenter", () => {
      rect.setAttribute("opacity", "1");
      tooltip.show(x + barW / 2, y, `<b>${fmt(low)} – ${fmt(high)}</b><br>${count} paths`);
    });
    rect.addEventListener("mouseleave", () => { rect.setAttribute("opacity", "0.82"); tooltip.hide(); });
  });
  container.appendChild(svg);
}

function timelineChart(container, timelines) { // Draw regime timelines across simulated periods.
  container.innerHTML = "";
  const width = 560;
  const rowHeight = 26;
  const labelWidth = 88;
  const chipSize = 8;
  const height = timelines.length * rowHeight + 8;
  const svg = createSvg(width, height);
  const slot = (width - labelWidth) / timelines[0].states.length;
  const tooltip = attachTooltip(container);
  const allStates = [...new Set(timelines.flatMap((t) => t.states))];
  timelines.forEach((timeline, rowIndex) => {
    const rowTop = 4 + rowIndex * rowHeight;
    svgElement(svg, "rect", {
      x: 2, y: rowTop + (rowHeight - 4 - chipSize) / 2,
      width: chipSize, height: chipSize, rx: 2, fill: timeline.color,
    });
    const label = svgElement(svg, "text", {
      x: 14, y: rowTop + 17, "font-size": 11, "font-weight": 700, fill: "#e6ecf7",
    });
    label.textContent = timeline.label;
    timeline.states.forEach((state, index) => {
      const rect = svgElement(svg, "rect", {
        x: labelWidth + index * slot, y: rowTop,
        width: Math.max(slot - 1, 1), height: rowHeight - 4,
        fill: colorForState(state, allStates.indexOf(state)),
      });
      rect.addEventListener("mouseenter", () => {
        rect.setAttribute("opacity", "0.85");
        tooltip.show(labelWidth + index * slot + slot / 2, rowTop, `Period ${index + 1}<br>${escapeHtml(labelForState(state))}`);
      });
      rect.addEventListener("mouseleave", () => { rect.setAttribute("opacity", "1"); tooltip.hide(); });
    });
  });
  container.appendChild(svg);
  const legend = document.createElement("div");
  legend.className = "legend";
  allStates.forEach((state, index) => {
    const item = document.createElement("span");
    item.innerHTML = `<span class="legend-dot" style="background:${colorForState(state, index)}"></span>${escapeHtml(labelForState(state))}`;
    legend.appendChild(item);
  });
  container.appendChild(legend);
}

/* ---------- Inputs ---------- */

function activeSource() { // Handle active source.
  return $("csv-enabled").checked ? "csv" : "yahoo";
}

function parseMarketTickers() { // Parse market tickers.
  return [...new Set(String($("yahoo-tickers").value || "")
    .split(/[,;\s]+/)
    .map((ticker) => ticker.trim().toUpperCase())
    .filter(Boolean))];
}

function setMarketTickers(tickers) { // Handle set market tickers.
  $("yahoo-tickers").value = [...new Set(tickers.map((ticker) => String(ticker).trim().toUpperCase()).filter(Boolean))].join(", ");
  $("yahoo-tickers").dispatchEvent(new Event("input", { bubbles: true }));
}

function syncUniversePreset() { // Update the interface for sync universe preset.
  const current = parseMarketTickers().join(",");
  document.querySelectorAll(".universe-preset").forEach((button) => {
    const selected = String(button.dataset.tickers || "").replaceAll(" ", "") === current;
    button.classList.toggle("active", selected);
    button.setAttribute("aria-pressed", String(selected));
  });
}

function renderTickerComposer() { // Render ticker composer.
  const tickers = parseMarketTickers();
  const container = $("market-ticker-chips");
  container.innerHTML = "";
  tickers.forEach((ticker) => {
    const token = document.createElement("span");
    token.className = "ticker-token";
    const symbol = document.createElement("strong");
    symbol.textContent = ticker;
    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "×";
    remove.setAttribute("aria-label", `Remove ${ticker}`);
    remove.addEventListener("click", () => setMarketTickers(tickers.filter((item) => item !== ticker)));
    token.append(symbol, remove);
    container.appendChild(token);
  });
  $("ticker-count").textContent = `${tickers.length} selected`;
  $("market-universe-summary").textContent = `${tickers.length} ${tickers.length === 1 ? "asset" : "assets"}`;
  syncUniversePreset();
}

function syncHistoryRange() { // Update the interface for sync history range.
  const start = $("yahoo-start").value;
  const end = $("yahoo-end").value;
  const endDate = end ? new Date(`${end}T12:00:00`) : new Date();
  document.querySelectorAll("#history-ranges button").forEach((button) => {
    let expected = button.dataset.start;
    if (button.dataset.years) {
      const date = new Date(endDate);
      date.setFullYear(date.getFullYear() - Number(button.dataset.years));
      expected = date.toISOString().slice(0, 10);
    }
    const selected = start === expected;
    button.classList.toggle("active", selected);
    button.setAttribute("aria-pressed", String(selected));
  });
  if (!start) $("market-window-summary").textContent = "Choose dates";
  else {
    const startYear = start.slice(0, 4);
    const endYear = end ? end.slice(0, 4) : "today";
    $("market-window-summary").textContent = `${startYear}–${endYear}`;
  }
}

function syncMacroVintageExplainer() { // Update the interface for sync macro vintage explainer.
  const pointInTime = $("macro-vintage").value === "initial_release";
  $("macro-vintage-explainer").innerHTML = pointInTime
    ? "Most realistic research mode. Uses historical releases to remove revision look-ahead and requires <code>FRED_API_KEY</code> on the server."
    : "Fastest setup. Release lags reduce timing bias, but revised observations still contain information unavailable at the time.";
}

function syncDataSourceUI() { // Update the interface for sync data source ui.
  const custom = activeSource() === "csv";
  const liveButton = $("data-source-live");
  const csvButton = $("data-source-csv");
  liveButton.classList.toggle("active", !custom);
  csvButton.classList.toggle("active", custom);
  liveButton.setAttribute("aria-pressed", String(!custom));
  csvButton.setAttribute("aria-pressed", String(custom));
  liveButton.querySelector(".source-status").textContent = custom ? "Select" : "Active";
  csvButton.querySelector(".source-status").textContent = custom ? "Active" : "Select";
  $("yahoo-group").classList.toggle("hidden", custom);
  if (custom) $("custom-data-toggle").open = true;
  $("market-source-summary").textContent = custom ? "Custom CSV" : "Live feeds";
  $("market-universe-summary").textContent = custom ? "From file" : `${parseMarketTickers().length} assets`;
  if (custom) $("market-window-summary").textContent = "File history";
  else syncHistoryRange();
}

function enhanceSelects(root = document) { // Initialize enhance selects.
  root.querySelectorAll("select:not([data-enhanced])").forEach((select) => {
    const wrapper = document.createElement("span");
    wrapper.className = "select-control";
    select.parentNode.insertBefore(wrapper, select);
    wrapper.appendChild(select);
    const arrow = document.createElement("span");
    arrow.className = "select-arrow";
    arrow.setAttribute("aria-hidden", "true");
    wrapper.appendChild(arrow);
    select.dataset.enhanced = "true";
  });
}

function setupMarketDataExperience() { // Initialize setup market data experience.
  enhanceSelects();
  $("yahoo-tickers").addEventListener("input", renderTickerComposer);
  [$("yahoo-start"), $("yahoo-end")].forEach((input) => input.addEventListener("input", syncHistoryRange));
  $("macro-vintage").addEventListener("change", syncMacroVintageExplainer);
  $("long-history").addEventListener("change", () => {
    const earliest = "1962-01-01";
    if ($("long-history").checked && (!$("yahoo-start").value || $("yahoo-start").value > earliest)) {
      $("yahoo-start").value = earliest;
      $("yahoo-start").dispatchEvent(new Event("input", { bubbles: true }));
    }
  });
  document.querySelectorAll(".universe-preset").forEach((button) => button.addEventListener("click", () => {
    setMarketTickers(String(button.dataset.tickers || "").split(","));
  }));
  const addTicker = () => { // Handle add ticker.
    const input = $("ticker-add");
    const additions = input.value.split(/[,;\s]+/).filter(Boolean);
    if (!additions.length) return;
    setMarketTickers([...parseMarketTickers(), ...additions]);
    input.value = "";
    input.focus();
  };
  $("ticker-add-btn").addEventListener("click", addTicker);
  $("ticker-add").addEventListener("keydown", (event) => {
    if (event.key !== "Enter") return;
    event.preventDefault();
    addTicker();
  });
  document.querySelectorAll("#history-ranges button").forEach((button) => button.addEventListener("click", () => {
    if (button.dataset.start) $("yahoo-start").value = button.dataset.start;
    else {
      const end = $("yahoo-end").value ? new Date(`${$("yahoo-end").value}T12:00:00`) : new Date();
      end.setFullYear(end.getFullYear() - Number(button.dataset.years));
      $("yahoo-start").value = end.toISOString().slice(0, 10);
    }
    $("yahoo-start").dispatchEvent(new Event("input", { bubbles: true }));
  }));
  const chooseSource = (custom) => { // Handle choose source.
    $("csv-enabled").checked = custom;
    $("custom-data-toggle").open = custom;
    syncDataSourceUI();
    toggleSourceGroups();
    saveControls();
    if (custom) $("custom-data-toggle").scrollIntoView({ behavior: "smooth", block: "nearest" });
  };
  $("data-source-live").addEventListener("click", () => chooseSource(false));
  $("data-source-csv").addEventListener("click", () => chooseSource(true));
  renderTickerComposer();
  syncHistoryRange();
  syncMacroVintageExplainer();
  syncDataSourceUI();
}

function resetResultsView() { // Handle reset results view.
  ["growth", "returns", "drawdowns", "correlations", "monthly", "lab", "compare", "diagnostics", "data"]
    .forEach((name) => {
      const content = $(`${name}-content`);
      if (content) content.classList.add("hidden");
    });
  document.querySelectorAll(".results-empty").forEach((el) => el.classList.remove("hidden"));
  $("diagnostics-empty").classList.remove("hidden");
  $("data-empty").classList.remove("hidden");
  $("intro").classList.remove("hidden");
}

function toggleSourceGroups() { // Update the interface for toggle source groups.
  if (state.loadResult) {
    state.loadResult = null;
    state.results = null;
    state.lastSimPayload = null;
    state.diagnostics = null;
    $("ticker-list").innerHTML = "";
    renderWeightEditor();
    $("preset-select").disabled = true;
    $("portfolio-status").textContent = "Data source changed — run the simulation again to refresh.";
    resetResultsView();
  }
  updateRunAvailability();
}

function thresholdPayload(selectId, fixedId) { // Handle threshold payload.
  const mode = $(selectId).value;
  return mode === "fixed" ? `fixed:${$(fixedId).value}` : mode;
}

function gatherLoadPayload() { // Collect load payload.
  const source = activeSource();
  const payload = { source };
  if (source === "yahoo") {
    payload.tickers = $("yahoo-tickers").value;
    payload.start = $("yahoo-start").value;
    payload.end = $("yahoo-end").value;
    payload.macro_vintage = $("macro-vintage").value;
    payload.proxies = $("yahoo-proxies").value;
    payload.long_history = $("long-history").checked;
    payload.synthetic = Array.from(document.querySelectorAll('#synthetic-options input[type="checkbox"]:checked')).map((el) => el.value);
    payload.synthetic_seed = Number($("synthetic-seed").value);
    payload.synthetic_method = $("synthetic-method").value;
    payload.synthetic_categories = $("synthetic-categories").value;
  } else {
    payload.csv_prices = null;
    payload.csv_macro = null;
    payload.asset_input = document.querySelector('input[name="asset-input"]:checked').value;
    payload.monthly = $("csv-monthly").checked;
    payload.growth_col = $("csv-growth").value || "growth";
    payload.inflation_col = $("csv-inflation").value || "inflation";
    payload.rate_col = $("csv-rate").value.trim();
  }
  return payload;
}

async function fillCsvPayload(payload) { // Load fill csv payload.
  if (payload.source === "csv") {
    payload.csv_prices = await readFile($("csv-prices").files[0]);
    payload.csv_macro = await readFile($("csv-macro").files[0]);
  }
}

function defaultDecumulationPhase() { // Handle default decumulation phase.
  const periods = Math.max(1, Math.round(Number($("periods").value) || 120));
  const initial = Math.max(0, Number($("initial-value").value) || 100);
  return {
    start_month: 1,
    end_month: periods,
    frequency: "monthly",
    annual_real_amount: Math.max(initial * 0.04, 1),
    spending_multiplier: 1,
  };
}

function syncDecumulationFromRows() { // Update the interface for sync decumulation from rows.
  if (!document.querySelector(".phase-row") && !document.querySelector(".event-row")) return;
  state.decumulation.phases = Array.from(document.querySelectorAll(".phase-row")).map((row, index) => {
    const prior = state.decumulation.phases[index] || {};
    const amountInput = row.querySelector('[data-field="annual_real_amount"]');
    const multiplierInput = row.querySelector('[data-field="spending_multiplier"]');
    return {
      start_month: Number(row.querySelector('[data-field="start_month"]').value),
      end_month: Number(row.querySelector('[data-field="end_month"]').value),
      frequency: row.querySelector('[data-field="frequency"]').value,
      annual_real_amount: amountInput ? Number(amountInput.value) : Number(prior.annual_real_amount || 0),
      spending_multiplier: multiplierInput ? Number(multiplierInput.value) : Number(prior.spending_multiplier || 1),
    };
  });
  state.decumulation.events = Array.from(document.querySelectorAll(".event-row")).map((row) => ({
    month: Number(row.querySelector('[data-field="month"]').value),
    real_amount: Number(row.querySelector('[data-field="real_amount"]').value),
  }));
}

function renderDecumulationEditor() { // Render decumulation editor.
  const periods = Math.max(1, Math.round(Number($("periods").value) || 120));
  const mode = $("decumulation-mode").value;
  if (!state.decumulation.initialized) {
    if (!state.decumulation.phases.length) state.decumulation.phases = [defaultDecumulationPhase()];
    state.decumulation.initialized = true;
  }
  state.decumulation.phases.forEach((phase) => {
    phase.start_month = Math.min(Math.max(1, Number(phase.start_month) || 1), periods);
    phase.end_month = Math.min(Math.max(phase.start_month, Number(phase.end_month) || periods), periods);
  });
  const phaseList = $("decumulation-phase-list");
  phaseList.innerHTML = state.decumulation.phases.length ? state.decumulation.phases.map((phase, index) => `
    <div class="planner-row phase-row" data-index="${index}">
      <span class="planner-row-index">${index + 1}</span>
      <label>Start month<input data-field="start_month" type="number" min="1" max="${periods}" step="1" value="${phase.start_month}"></label>
      <label>End month<input data-field="end_month" type="number" min="1" max="${periods}" step="1" value="${phase.end_month}"></label>
      <label>Frequency<select data-field="frequency"><option value="monthly" ${phase.frequency === "monthly" ? "selected" : ""}>Monthly</option><option value="quarterly" ${phase.frequency === "quarterly" ? "selected" : ""}>Quarterly</option><option value="annual" ${phase.frequency === "annual" ? "selected" : ""}>Annual</option></select></label>
      ${mode === "safe_rate"
        ? `<label>Spending multiplier<input data-field="spending_multiplier" type="number" min="0.01" max="10" step="0.05" value="${phase.spending_multiplier ?? 1}"><span class="hint">× base safe spending</span></label>`
        : `<label>Annual real spending<input data-field="annual_real_amount" type="number" min="0.01" step="100" value="${phase.annual_real_amount ?? 0}"><span class="hint">${fmt((phase.annual_real_amount || 0) / 12, 0)} / month equivalent</span></label>`}
      <button type="button" class="planner-remove" data-remove-phase="${index}" aria-label="Remove phase">×</button>
    </div>`).join("") : '<p class="planner-empty">No recurring phases. Add a phase or use one-time expenses only.</p>';
  const eventList = $("decumulation-event-list");
  eventList.innerHTML = state.decumulation.events.length
    ? state.decumulation.events.map((event, index) => `
      <div class="planner-row event-row" data-index="${index}">
        <span class="planner-row-index">${index + 1}</span>
        <label>Month<input data-field="month" type="number" min="1" max="${periods}" step="1" value="${event.month}"></label>
        <label>Real amount<input data-field="real_amount" type="number" min="0.01" step="100" value="${event.real_amount}"></label>
        <button type="button" class="planner-remove" data-remove-event="${index}" aria-label="Remove expense">×</button>
      </div>`).join("")
    : '<p class="planner-empty">No one-time expenses. Add only costs that are not part of recurring spending.</p>';
  phaseList.querySelectorAll("input, select").forEach((input) => input.addEventListener("change", syncDecumulationFromRows));
  eventList.querySelectorAll("input, select").forEach((input) => input.addEventListener("change", syncDecumulationFromRows));
  phaseList.querySelectorAll("[data-remove-phase]").forEach((button) => button.addEventListener("click", () => {
    syncDecumulationFromRows();
    state.decumulation.phases.splice(Number(button.dataset.removePhase), 1);
    renderDecumulationEditor();
    saveControls();
  }));
  eventList.querySelectorAll("[data-remove-event]").forEach((button) => button.addEventListener("click", () => {
    syncDecumulationFromRows();
    state.decumulation.events.splice(Number(button.dataset.removeEvent), 1);
    renderDecumulationEditor();
    saveControls();
  }));
}

function gatherDecumulation() { // Collect decumulation.
  syncDecumulationFromRows();
  const enabled = $("decumulation-enabled").checked;
  return {
    enabled,
    mode: $("decumulation-mode").value,
    phases: state.decumulation.phases.map((phase) => ({ ...phase })),
    one_time_expenses: state.decumulation.events.map((event) => ({ ...event })),
    policy: {
      type: $("decumulation-policy").value,
      review_months: 12,
      upper_guardrail: Number($("guardrail-upper").value) / 100,
      lower_guardrail: Number($("guardrail-lower").value) / 100,
      adjustment: Number($("guardrail-adjustment").value) / 100,
      floor: Number($("guardrail-floor").value) / 100,
      ceiling: Number($("guardrail-ceiling").value) / 100,
      skip_inflation_after_negative_real_return: $("guardrail-skip-inflation").checked,
    },
    safe_rate: {
      objective: $("decumulation-objective").value,
      target_probability: Number($("decumulation-target").value) / 100,
      minimum_bequest: Number($("decumulation-bequest").value),
      maximum_rate: 0.25,
      precision: 0.0005,
    },
    annual_inflation_fallback: Number($("decumulation-inflation").value) / 100,
  };
}

function gatherScenario() { // Collect scenario.
  const quadrantModel = $("model-kind").value === "quadrant";
  const taxCountry = $("tax-country").value;
  const decumulationEnabled = $("decumulation-enabled").checked;
  return {
    growth_threshold: thresholdPayload("growth-threshold", "growth-fixed"),
    inflation_threshold: thresholdPayload("inflation-threshold", "inflation-fixed"),
    macro_lag: Number($("macro-lag").value),
    transition_uncertainty: Number($("transition-uncertainty").value),
    periods: Number($("periods").value),
    paths: Number($("paths").value),
    seed: Number($("seed").value),
    start_state: $("start-state").value,
    distribution: "mnts",
    rebalance: $("rebalance").value,
    cost_bps: ["legacy", "buy_hold"].includes($("rebalance").value) ? 0 : Number($("cost-bps").value),
    state_dependent_liquidity: $("state-dependent-liquidity").checked,
    contribution: Number($("contribution").value),
    contribution_allocation: $("contribution-allocation").value,
    withdrawal: decumulationEnabled ? Number($("withdrawal").value) : 0,
    withdrawal_start_period: decumulationEnabled ? Number($("withdrawal-start-period").value) : 1,
    decumulation: gatherDecumulation(),
    initial_value: Number($("initial-value").value),
    target_wealth: Number($("target-wealth").value),
    expense_ratios: $("expense-ratios").value,
    leverage_multiple: Number($("leverage-multiple").value),
    financing_rate: Number($("financing-rate").value),
    financing_inflation_sensitivity: Number($("financing-inflation-sensitivity").value),
    maintenance_margin: Number($("maintenance-margin").value),
    tax_country: taxCountry,
    tax_regime: taxCountry === "IT" ? $("tax-regime").value : "none",
    asset_tax_metadata: taxCountry === "IT" ? gatherTaxMetadata() : {},
    italy_wealth_tax: Number($("italy-wealth-tax").value),
    italy_wealth_tax_mode: $("italy-wealth-tax-mode").value,
    tax_terminal_liquidation: $("tax-terminal-liquidation").checked,
    tax_wrapper_benchmark: $("tax-wrapper-benchmark").checked,
    tax_start_date: $("tax-start-date").value,
    workers: $("workers").value === "" ? null : Number($("workers").value),
    risk_free_rate: Number($("risk-free").value),
    annual_inflation: Number($("annual-inflation").value),
    base_currency: $("base-currency").value,
    currency_map: $("currency-map").value,
    use_correlation_override: $("use-corr-override").checked,
    correlation_blend: Number($("corr-blend").value),
    correlation_override_targets: gatherCorrelationTargets(),
    model: $("model-kind").value,
    hmm_states: Number($("hmm-states").value),
    threshold_window: Number($("threshold-window").value),
    duration_model: $("duration-model").value,
    min_regime_duration: Number($("min-regime-duration").value),
    garch: $("garch").checked,
    volatility_model: $("volatility-model").value,
    calibrate_dependence: $("calibrate-dependence").checked,
    select_hyperparameters: quadrantModel && $("walk-forward").checked && $("select-hyperparameters").checked,
    walk_forward: $("walk-forward").checked,
    probabilistic_regimes: quadrantModel && $("probabilistic-regimes").checked,
    regime_temperature: Number($("regime-temperature").value),
    regime_smoothing_window: Number($("regime-smoothing-window").value),
    regime_hysteresis: Number($("regime-hysteresis").value),
    regime_confirmation_periods: Number($("regime-confirmation-periods").value),
    duration_prior_strength: Number($("duration-prior-strength").value),
    mean_prior_strength: Number($("mean-prior-strength").value),
    parameter_draws: quadrantModel ? Number($("parameter-draws").value) : 0,
    parameter_block_size: Number($("parameter-block-size").value),
    parameter_seed: $("parameter-seed").value.trim() === "" ? null : Number($("parameter-seed").value),
    joint_macro: quadrantModel && $("joint-macro").checked,
    macro_model: $("macro-model").value,
    macro_parameter_uncertainty: $("macro-parameter-uncertainty").checked,
    structural_returns: $("structural-returns").checked,
    economic_returns: quadrantModel && $("economic-returns").checked ? {
      ...(() => {
        const extra = JSON.parse($("economic-extra").value.trim() || "{}");
        if (!extra || Array.isArray(extra) || typeof extra !== "object") {
          throw new Error("Advanced economic assumptions must be a JSON object.");
        }
        return extra;
      })(),
      yield_model: $("economic-yield-model").value,
      equity_rate_mode: $("economic-equity-mode").value,
      macro_stress: $("economic-macro-stress").value,
      return_anchors: $("economic-anchors").checked,
      rate_stress: $("economic-rate-stress").checked,
      equity_real_return: Number($("equity-real-anchor").value) / 100,
      inflation_anchor: Number($("economic-inflation-anchor").value) / 100,
      anchor_strength: Number($("economic-anchor-strength").value),
      equity_rate_duration: Number($("equity-rate-duration").value),
      bond_yield_col: $("economic-yield-column").value.trim(),
    } : null,
    asset_classes: $("asset-classes").value,
    asset_durations: $("asset-durations").value,
    asset_income_yields: $("asset-income-yields").value,
    macro_transition_weight: Number($("macro-transition-weight").value),
    dynamic_correlation: $("dynamic-correlation").checked,
    dcc_alpha: Number($("dcc-alpha").value),
    dcc_beta: Number($("dcc-beta").value),
    dcc_asymmetry: Number($("dcc-asymmetry").value),
  };
}

function updateResourceEstimate() { // Update resource estimate.
  $("run-btn").textContent = "Run analysis";
}

function validateScenario() { // Validate validate scenario.
  const errors = [];
  if (activeSource() === "csv" && (!$('csv-prices').files.length || !$('csv-macro').files.length)) {
    errors.push("Attach both asset and macro CSV files to use custom data.");
  }
  const dccTotal = Number($("dcc-alpha").value) + Number($("dcc-beta").value) + Number($("dcc-asymmetry").value);
  if ($("dynamic-correlation").checked && dccTotal >= 1) {
    errors.push("Dynamic-correlation α + β + γ must be below 1.");
  }
  if ($("base-currency").value.trim().length !== 3) {
    errors.push("Portfolio currency must be a three-letter ISO code.");
  }
  const leverage = Number($("leverage-multiple").value);
  const margin = Number($("maintenance-margin").value) / 100;
  if (leverage > 1 && ["legacy", "buy_hold"].includes($("rebalance").value)) {
    errors.push("Leverage requires monthly, quarterly, or annual rebalancing.");
  }
  if (leverage === 1 && margin > 0) {
    errors.push("Maintenance margin only applies when leverage is greater than 1.0x.");
  }
  if (leverage > 1 && margin >= 1 / leverage) {
    errors.push("Maintenance margin must be below the initial equity margin for the selected leverage.");
  }
  const italianTaxes = $("tax-country").value === "IT";
  if (italianTaxes && $("rebalance").value === "legacy") {
    errors.push("Italian tax accounting requires holdings-based accounting, not legacy weighted returns.");
  }
  if (italianTaxes && leverage > 1) {
    errors.push("Italian tax accounting is not available with leveraged portfolios.");
  }
  if ($("contribution-allocation").value === "underweight_first" && $("rebalance").value === "legacy") {
    errors.push("Underweight-first contributions require holdings-based accounting.");
  }
  if ($("contribution-allocation").value === "underweight_first" && leverage > 1) {
    errors.push("Underweight-first contributions are not available with leverage.");
  }
  if ($("state-dependent-liquidity").checked && leverage > 1) {
    errors.push("State-dependent trading costs are not available with leverage.");
  }
  if (!(Number($("initial-value").value) > 0)) {
    errors.push("Initial portfolio value must be positive.");
  }
  if (!(Number($("target-wealth").value) > 0)) {
    errors.push("Target wealth must be positive.");
  }
  const periods = Number($("periods").value);
  const paths = Number($("paths").value);
  const workerValue = $("workers").value;
  const workers = workerValue === "" ? null : Number(workerValue);
  if (!Number.isInteger(periods) || periods < 1 || periods > 360) {
    errors.push("Periods must be between 1 and 360.");
  }
  const decumulationEnabled = $("decumulation-enabled").checked;
  if (decumulationEnabled) {
    const plan = gatherDecumulation();
    if (!plan.phases.length && !plan.one_time_expenses.length) errors.push("Add at least one spending phase or one-time expense.");
    const sorted = [...plan.phases].sort((a, b) => a.start_month - b.start_month);
    sorted.forEach((phase, index) => {
      if (!Number.isInteger(phase.start_month) || !Number.isInteger(phase.end_month) || phase.start_month < 1 || phase.end_month > periods || phase.end_month < phase.start_month) {
        errors.push(`Phase ${index + 1} must use valid inclusive months within the simulation horizon.`);
      }
      if (plan.mode === "manual" && !(phase.annual_real_amount > 0)) errors.push(`Phase ${index + 1} requires positive annual real spending.`);
      if (plan.mode === "safe_rate" && !(phase.spending_multiplier > 0)) errors.push(`Phase ${index + 1} requires a positive spending multiplier.`);
      if (index && phase.start_month <= sorted[index - 1].end_month) errors.push("Recurring spending phases cannot overlap.");
    });
    plan.one_time_expenses.forEach((event, index) => {
      if (!Number.isInteger(event.month) || event.month < 1 || event.month > periods || !(event.real_amount > 0)) errors.push(`One-time expense ${index + 1} needs a valid month and positive amount.`);
    });
    if (!(plan.safe_rate.target_probability > 0 && plan.safe_rate.target_probability < 1)) errors.push("Target probability must be between 0% and 100%.");
    if (plan.safe_rate.objective === "minimum_bequest" && plan.safe_rate.minimum_bequest < 0) errors.push("Minimum bequest cannot be negative.");
  }
  if (!Number.isInteger(paths) || paths < 1 || paths > 500000) {
    errors.push("Paths must be between 1 and 500,000.");
  }
  if (workers !== null && (!Number.isInteger(workers) || workers < 1 || workers > 16)) {
    errors.push("Workers must be between 1 and 16.");
  }
  return errors;
}

function updateMethodologyControls() { // Update methodology controls.
  const isHMM = $("model-kind").value === "hmm";
  const legacy = ["legacy", "buy_hold"].includes($("rebalance").value);
  const italianTaxes = $("tax-country").value === "IT";
  $("quadrant-calibration").classList.toggle("hidden", isHMM);
  $("hmm-states-group").classList.toggle("hidden", !isHMM);
  $("threshold-window-group").classList.toggle("hidden", isHMM);
  $("advanced-regime-controls").classList.toggle("hidden", isHMM);
  $("walk-forward-group").classList.toggle("hidden", isHMM);
  $("correlation-override-controls").classList.toggle("hidden", isHMM);
  $("corr-blend-group").classList.toggle("hidden", isHMM);
  $("start-state-group").classList.toggle("hidden", isHMM);
  $("min-duration-group").classList.toggle("hidden", $("duration-model").value !== "semi_markov");
  $("cost-bps").disabled = legacy;
  $("cost-bps-group").classList.toggle("methodology-muted", legacy);
  document.querySelectorAll(".tax-settings").forEach((element) => element.classList.toggle("hidden", !italianTaxes));
  const wrapperUnavailable = $("tax-regime").value === "italy_managed" || !$("tax-terminal-liquidation").checked;
  $("tax-wrapper-benchmark").disabled = wrapperUnavailable;
  $("joint-macro").disabled = isHMM;
  $("macro-model").disabled = isHMM || !$("joint-macro").checked;
  $("macro-parameter-uncertainty").disabled = isHMM || !$("joint-macro").checked;
  $("structural-returns").disabled = isHMM || !$("joint-macro").checked;
  $("dynamic-correlation").disabled = false;
  $("parameter-draws").disabled = isHMM;
  $("transition-uncertainty").disabled = Number($("parameter-draws").value) > 0;
  $("volatility-model").disabled = !$("garch").checked;
  $("garch-hint").textContent = $("volatility-model").value === "qarch"
    ? "Experimental QARCH uses 12 months of return history, including interactions across months. Slower than GARCH; improved forecasts are not yet established."
    : "GARCH is applied to the calibrated MNTS innovations in each macro quadrant.";
  updateWithdrawalStartControl();
  updateRunAvailability();
}

function updateWithdrawalStartControl() { // Update withdrawal start control.
  const fields = $("decumulation-fields");
  const hint = $("withdrawal-start-hint");
  const periods = Math.max(1, Math.round(Number($("periods").value) || 1));
  const enabled = $("decumulation-enabled").checked;
  fields.querySelectorAll("input, select, button").forEach((control) => { control.disabled = !enabled; });
  fields.setAttribute("aria-disabled", String(!enabled));
  $("guardrail-settings").classList.toggle("hidden", $("decumulation-policy").value !== "guyton_klinger");
  $("bequest-field").classList.toggle("hidden", $("decumulation-objective").value !== "minimum_bequest");
  $("safe-rate-btn").classList.toggle("hidden", !enabled || $("decumulation-mode").value !== "safe_rate");
  if (enabled) $("safe-rate-btn").disabled = false;
  if (!enabled) {
    hint.textContent = "Turn on decumulation to configure spending.";
  } else if ($("decumulation-mode").value === "safe_rate") {
    hint.textContent = `The solver tests 0–25% in 0.05-point steps on the same ${Number($("paths").value).toLocaleString()} paths.`;
  } else {
    hint.textContent = `${state.decumulation.phases.length} phase${state.decumulation.phases.length === 1 ? "" : "s"}; month 1 means spending begins immediately.`;
  }
}

function gatherCorrelationTargets() { // Collect correlation targets.
  const targets = {};
  document.querySelectorAll("#corr-sliders input[type='range']").forEach((slider) => {
    targets[slider.dataset.state] = Number(slider.value);
  });
  return targets;
}

/* ---------- Portfolio editor ---------- */

function renderTickerChecklist(tickers, defaults) { // Render ticker checklist.
  const container = $("ticker-list");
  container.innerHTML = "";
  tickers.forEach((ticker) => {
    const label = document.createElement("label");
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.value = ticker;
    checkbox.checked = defaults.includes(ticker);
    checkbox.addEventListener("change", renderWeightEditor);
    label.appendChild(checkbox);
    label.appendChild(document.createTextNode(ticker));
    container.appendChild(label);
  });
}

function selectedTickers() { // Handle selected tickers.
  return Array.from(document.querySelectorAll('#ticker-list input[type="checkbox"]:checked')).map((el) => el.value);
}

function defaultTaxMetadata(ticker) { // Handle default tax metadata.
  const base = String(ticker).replace(/_SIM$/, "").replace(/SIM$/, "");
  const government = ["IEF", "TLT", "SHY", "TIP"].includes(base);
  return {
    category: government ? "government_bond_fund" : "fund",
    government_bond_fraction: government ? 1 : 0,
    annual_income_yield: 0,
    foreign_withholding_rate: 0,
    foreign_tax_credit_rate: 0,
    financial_transaction_tax_rate: 0,
    account_location: "domestic",
  };
}

function gatherTaxMetadata() { // Collect tax metadata.
  const metadata = {};
  selectedTickers().forEach((ticker) => {
    metadata[ticker] = { ...(state.taxMetadata[ticker] || defaultTaxMetadata(ticker)) };
  });
  return metadata;
}

function renderTaxInstrumentEditor() { // Render tax instrument editor.
  const container = $("tax-instrument-editor");
  if (!container) return;
  container.innerHTML = "";
  selectedTickers().forEach((ticker) => {
    const metadata = state.taxMetadata[ticker] || defaultTaxMetadata(ticker);
    state.taxMetadata[ticker] = metadata;
    const row = document.createElement("div");
    row.className = "tax-instrument-row";
    const symbol = document.createElement("strong");
    symbol.textContent = ticker;
    row.appendChild(symbol);

    const addSelect = (labelText, key, options) => { // Handle add select.
      const label = document.createElement("label");
      label.appendChild(document.createTextNode(labelText));
      const select = document.createElement("select");
      options.forEach(([value, text]) => {
        const option = document.createElement("option");
        option.value = value; option.textContent = text; select.appendChild(option);
      });
      select.value = metadata[key];
      select.addEventListener("change", () => { metadata[key] = select.value; updateRunAvailability(); });
      label.appendChild(select); row.appendChild(label);
    };
    const addPercent = (labelText, key, max = 100) => { // Handle add percent.
      const label = document.createElement("label");
      label.appendChild(document.createTextNode(labelText));
      const input = document.createElement("input");
      input.type = "number"; input.min = "0"; input.max = String(max); input.step = "0.1";
      input.value = String(Number((Number(metadata[key] || 0) * 100).toFixed(4)));
      input.addEventListener("input", () => { metadata[key] = Number(input.value || 0) / 100; updateRunAvailability(); });
      label.appendChild(input); row.appendChild(label);
    };

    addSelect("Category", "category", [
      ["standard", "Direct security"], ["fund", "Fund / ETF"],
      ["government_bond", "Government bond"], ["government_bond_fund", "Government-bond fund"],
    ]);
    addPercent("Govt share %", "government_bond_fraction");
    addPercent("Italian FTT %", "financial_transaction_tax_rate", 5);
    addSelect("Account", "account_location", [["domestic", "Italian intermediary"], ["foreign", "Foreign account"]]);
    container.appendChild(row);
  });
}

let assetColors = {};

function assetColor(ticker) { // Handle asset color.
  if (!assetColors[ticker] && state.loadResult) {
    const index = state.loadResult.tickers.indexOf(ticker);
    assetColors[ticker] = STATE_PALETTE[Math.max(index, 0) % STATE_PALETTE.length];
  }
  return assetColors[ticker] || "#3b82f6";
}

function renderWeightEditor() { // Render weight editor.
  const selected = selectedTickers();
  const container = $("allocation-list");
  container.innerHTML = "";
  if (!selected.length) {
    container.innerHTML = "<p class='status'>No assets selected.</p>";
    state.selected = selected;
    updateWeightTotal();
    renderTaxInstrumentEditor();
    return;
  }
  selected.forEach((ticker) => {
    const pill = document.createElement("div");
    pill.className = "asset-pill";
    const swatch = document.createElement("span");
    swatch.className = "asset-swatch";
    swatch.style.background = assetColor(ticker);
    const name = document.createElement("span");
    name.className = "asset-ticker";
    name.textContent = ticker;
    const input = document.createElement("input");
    input.type = "number";
    input.min = "0";
    input.max = "100";
    input.step = "1";
    input.className = "asset-weight";
    const weight = state.weights[ticker] ?? defaultWeight(ticker);
    state.weights[ticker] = weight;
    input.value = weight;
    input.addEventListener("input", () => { state.weights[ticker] = Number(input.value); updateWeightTotal(); });
    const unit = document.createElement("span");
    unit.className = "asset-pct";
    unit.textContent = "%";
    const remove = document.createElement("button");
    remove.className = "asset-remove";
    remove.type = "button";
    remove.title = "Remove asset";
    remove.textContent = "×";
    remove.addEventListener("click", () => {
      const checkbox = document.querySelector(`#ticker-list input[value="${CSS.escape(ticker)}"]`);
      if (checkbox) checkbox.checked = false;
      delete state.weights[ticker];
      renderWeightEditor();
    });
    pill.append(swatch, name, input, unit, remove);
    container.appendChild(pill);
  });
  state.selected = selected;
  updateWeightTotal();
  renderTaxInstrumentEditor();
}

function updateWeightTotal() { // Update weight total.
  const selected = selectedTickers();
  const total = selected.reduce((sum, ticker) => sum + (Number(state.weights[ticker]) || 0), 0);
  refreshAllocationPreview(selected.map((ticker) => ({ ticker, weight: Number(state.weights[ticker]) || 0, color: assetColor(ticker) })));
  const el = $("weight-total");
  el.textContent = `Total: ${total.toFixed(1)}% — the simulation normalizes this to 100%.`;
  el.style.color = total <= 0 ? "var(--danger)" : "var(--muted)";
  updateRunAvailability();
}

function updateRunAvailability() { // Update run availability.
  refreshScenarioPreview();
  updateResourceEstimate();
  const selected = selectedTickers();
  const total = selected.reduce((sum, ticker) => sum + (Number(state.weights[ticker]) || 0), 0);
  const errors = validateScenario();
  const status = $("scenario-status");
  if (errors.length) {
    status.textContent = errors.join(" ");
    status.style.color = "var(--danger)";
  } else {
    status.textContent = "";
  }
  const hasData = Boolean(state.loadResult);
  $("run-btn").disabled = errors.length > 0 || (hasData && (selected.length === 0 || total <= 0));
  if (state.results && state.lastSimPayload) {
    const stale = JSON.stringify(gatherSimPayload()) !== JSON.stringify(state.lastSimPayload);
    $("stale-results").classList.toggle("hidden", !stale);
  } else {
    $("stale-results").classList.add("hidden");
  }
  updateGuide();
}

function updateGuide() { // Update guide.
  const guideStatus = $("guide-status");
  if (!guideStatus) return;
  const selected = selectedTickers();
  const total = selected.reduce((sum, ticker) => sum + (Number(state.weights[ticker]) || 0), 0);
  const loaded = Boolean(state.loadResult);
  const portfolioReady = loaded && selected.length > 0 && total > 0;
  const methodologyReady = portfolioReady && validateScenario().length === 0;
  const completed = [loaded, portfolioReady, methodologyReady, Boolean(state.results), Boolean(state.results)];
  const activeIndex = completed.findIndex((step) => !step);
  ["data", "portfolio", "methodology", "run", "read"].forEach((name, index) => {
    const step = $(`guide-${name}`);
    step.classList.toggle("complete", completed[index]);
    step.classList.toggle("active", index === activeIndex);
  });
  if (!loaded && activeSource() === "csv") guideStatus.textContent = "Next: attach both asset and macro CSV files.";
  else if (!loaded) guideStatus.textContent = "Loading market data — this happens automatically.";
  else if (!portfolioReady) guideStatus.textContent = "Next: select at least one ticker and set a positive weight.";
  else if (!methodologyReady) guideStatus.textContent = "Next: resolve the highlighted methodology setting.";
  else if (!state.results) guideStatus.textContent = "Ready: click Run analysis.";
  else if (state.lastSimPayload && JSON.stringify(gatherSimPayload()) !== JSON.stringify(state.lastSimPayload)) guideStatus.textContent = "Inputs changed: run the simulation again to refresh the results.";
  else guideStatus.textContent = "Scenario ready: inspect Results, Diagnostics, or Data.";
}

function gatherWeights() { // Collect weights.
  const weights = {};
  selectedTickers().forEach((ticker) => { weights[ticker] = Number(state.weights[ticker]) || 0; });
  return weights;
}

function resolvePreset(preset, tickers) {
  const weights = {};
  const missing = [];
  Object.entries(preset.weights).forEach(([base, weight]) => {
    const ticker = tickers.find((candidate) => candidate === base)
      || tickers.find((candidate) => tickerBase(candidate) === base);
    if (ticker) weights[ticker] = weight;
    else missing.push(base);
  });
  return { selected: Object.keys(weights), weights, missing };
}

function setPortfolio(portfolio) {
  const selected = new Set(portfolio.selected);
  document.querySelectorAll("#ticker-list input[type='checkbox']").forEach((checkbox) => {
    checkbox.checked = selected.has(checkbox.value);
  });
  state.weights = { ...portfolio.weights };
  renderWeightEditor();
}

async function applyPreset() {
  const name = $("preset-select").value;
  if (!name || !state.loadResult) return;
  const preset = state.loadResult.presets.find((p) => p.name === name);
  if (!preset) return;
  const select = $("preset-select");
  const previousTickers = $("yahoo-tickers").value;
  let expandedUniverse = false;
  select.disabled = true;
  try {
    const portfolio = resolvePreset(preset, state.loadResult.tickers);
    if (portfolio.missing.length) {
      if (activeSource() === "csv") {
        throw new Error(`${name} needs ${portfolio.missing.join(", ")}. Include these tickers in your CSV to use this portfolio.`);
      }
      setMarketTickers([...parseMarketTickers(), ...Object.keys(preset.weights)]);
      expandedUniverse = true;
      if (!await onLoad({ preset })) throw new Error(`Could not load all assets for ${name}. Your allocation was kept.`);
    } else {
      setPortfolio(portfolio);
    }
    saveControls();
    notify(`Applied ${name}`, "success");
  } catch (error) {
    if (expandedUniverse) {
      $("yahoo-tickers").value = previousTickers;
      $("yahoo-tickers").dispatchEvent(new Event("input", { bubbles: true }));
    }
    select.value = "";
    notify(error.message, "error");
  } finally {
    select.disabled = !state.loadResult;
  }
}

function populatePresets(presets) { // Handle populate presets.
  const select = $("preset-select");
  const current = select.value;
  select.innerHTML = '<option value="">Choose a portfolio…</option>';
  (presets || []).forEach((preset) => {
    const option = document.createElement("option");
    option.value = preset.name;
    option.textContent = preset.name;
    select.appendChild(option);
  });
  select.value = current && presets.some((p) => p.name === current) ? current : "";
  select.disabled = !(presets || []).length;
}

/* ---------- Tabs ---------- */

function switchTab(tabId) { // Update the interface for switch tab.
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    const active = btn.dataset.tab === tabId;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
    btn.tabIndex = active ? 0 : -1;
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => panel.classList.toggle("active", panel.id === tabId));
}

function focusResults() { // Handle focus results.
  document.querySelectorAll(".settings-panel > details").forEach((details) => { details.open = false; });
  const tabs = $("result-tabs");
  tabs.scrollIntoView({ behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
  document.querySelector(`#result-tabs .tab-btn.active`)?.focus({ preventScroll: true });
}

function editScenario() { // Handle edit scenario.
  const settings = $("simulation-settings");
  settings.open = true;
  settings.scrollIntoView({ behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "center" });
  $("periods").focus({ preventScroll: true });
}

/* ---------- Results rendering ---------- */

function renderTables(preview) { // Render tables.
  renderTable("macro-preview", preview.macro);
  renderTable("returns-preview", preview.returns);
}

function renderTable(elementId, data) { // Render table.
  const el = $(elementId);
  if (!data || !data.rows.length) { el.innerHTML = "<p class='status'>No data.</p>"; return; }
  el.innerHTML = "<table><thead><tr>" + data.columns.map((c) => `<th>${escapeHtml(c)}</th>`).join("") + "</tr></thead><tbody>" +
    data.rows.map((row) => "<tr>" + row.map((value) => `<td>${escapeHtml(value === null || value === undefined ? "" : fmtNumber(value))}</td>`).join("") + "</tr>").join("") +
    "</tbody></table>";
}

function renderCoverage(coverage) { // Render coverage.
  const rows = Object.entries(coverage || {}).map(([ticker, range]) => [ticker, range.first, range.last]);
  $("coverage-table").innerHTML = rows.length
    ? "<table><thead><tr><th>Ticker</th><th>First</th><th>Last</th></tr></thead><tbody>" +
      rows.map((row) => `<tr><td>${escapeHtml(row[0])}</td><td>${row[1]}</td><td>${row[2]}</td></tr>`).join("") +
      "</tbody></table>"
    : "<p class='status'>No coverage data.</p>";
}

const GRADE_LABELS = { A: "High confidence", B: "Moderate confidence", C: "Proxy / weak", X: "Not feasible" };
const GRADE_COLORS = { A: "#10b981", B: "#f59e0b", C: "#f97316", X: "#ef4444" };

function renderSyntheticReport(report) { // Render synthetic report.
  const container = $("synthetic-report");
  const entries = Object.entries(report || {});
  $("synthetic-card").classList.toggle("hidden", entries.length === 0);
  if (!entries.length) {
    container.innerHTML = "<p class='status'>No synthetic backfill assets selected.</p>";
    return;
  }
  const rows = entries.map(([asset, info]) => {
    const counts = Object.entries(info.observations_by_regime || {})
      .map(([state, count]) => `${labelForState(state)}: ${count}`)
      .join(" · ");
    return "<tr>" +
      `<td><strong>${escapeHtml(asset)}</strong></td>` +
      `<td><span class="grade-badge" style="color:${GRADE_COLORS[info.grade] || "var(--muted)"};border-color:${GRADE_COLORS[info.grade] || "var(--border)"}">${escapeHtml(info.grade)} · ${escapeHtml(GRADE_LABELS[info.grade] || info.grade)}</span></td>` +
      `<td>${escapeHtml(info.category || "-")}</td>` +
      `<td>${Number(info.history_months || 0)}</td>` +
      `<td>${info.factor_r2 === null || info.factor_r2 === undefined ? "-" : fmt(info.factor_r2, 2)}</td>` +
      `<td>${escapeHtml(counts || "-")}</td>` +
      `<td><span class="hint">${escapeHtml((info.warnings || []).join(" "))}</span></td>` +
      "</tr>";
  });
  container.innerHTML = "<table><thead><tr>" +
    "<th>Asset</th><th>Feasibility</th><th>Category</th><th>Observed months</th><th>Factor R²</th><th>Observations by regime</th><th>Warnings</th>" +
    "</tr></thead><tbody>" + rows.join("") + "</tbody></table>";
}

const DISTRIBUTION_LABELS = {
  mnts: "MNTS-GARCH",
};

function renderScenarioChips(payload, data) { // Render scenario chips.
  const el = $("scenario-chips");
  if (!payload) { el.innerHTML = ""; return; }
  const chips = [];
  Object.entries(payload.weights || {}).forEach(([ticker, weight]) => {
    if (Number(weight) > 0) chips.push(`${ticker} ${Number(weight).toFixed(0)}%`);
  });
  chips.push(`${payload.periods} periods x ${payload.paths} paths`);
  chips.push(`Target ${formatMetricValue("target_wealth", payload.target_wealth, data.currency)}`);
  if (Number(payload.contribution) > 0) chips.push(`+${fmt(payload.contribution, 0)}/period`);
  if (payload.decumulation?.enabled) {
    const phases = payload.decumulation.phases || [];
    const events = payload.decumulation.one_time_expenses || [];
    chips.push(`${phases.length} retirement phase${phases.length === 1 ? "" : "s"}${events.length ? ` + ${events.length} one-time` : ""}`);
    chips.push(payload.decumulation.mode === "safe_rate" ? "Safe-rate planning" : payload.decumulation.policy?.type === "guyton_klinger" ? "Guardrails" : "Fixed real spending");
  } else if (Number(payload.withdrawal) > 0) {
    chips.push(`−${fmt(payload.withdrawal, 0)}/period from month ${payload.withdrawal_start_period}`);
  }
  if (payload.tax_country === "IT") chips.push(`Italy · ${String(payload.tax_regime).replace("italy_", "")}`);
  chips.push(data.terms === "real" ? "Real terms" : "Nominal");
  chips.push(data.currency);
  chips.push(payload.garch && payload.volatility_model === "qarch"
    ? "MNTS-QARCH" : DISTRIBUTION_LABELS[payload.distribution] || payload.distribution);
  chips.push(payload.model === "hmm" ? `HMM · ${payload.hmm_states} states` : "Quadrant model");
  chips.push(payload.duration_model === "semi_markov" ? "HSMM explicit durations" : "Markov durations");
  if (payload.probabilistic_regimes) chips.push("HSMM-filtered moment weights");
  if (Number(payload.parameter_draws) > 0) chips.push(`${payload.parameter_draws} parameter draws`);
  if (payload.joint_macro) chips.push("Joint macro paths");
  if (payload.structural_returns) chips.push("Structural asset links");
  if (payload.state_dependent_liquidity) chips.push("Regime liquidity costs");
  if (payload.dynamic_correlation) chips.push("Dynamic dependence");
  if (Number(payload.leverage_multiple || 1) > 1) chips.push(`${Number(payload.leverage_multiple).toFixed(1)}x leverage`);
  el.innerHTML = chips.map((text) => `<span class="chip">${escapeHtml(text)}</span>`).join("");
}

function renderMethodologyReport(data) { // Render methodology report.
  const methodology = data.methodology || {};
  const validation = data.validation?.summary || {};
  const validationAvailable = Boolean(data.validation?.summary);
  const hsmmActive = methodology.duration_model_kind === "hidden_semi_markov_explicit_duration";
  const safeguards = [
    [methodology.point_in_time, methodology.point_in_time ? "Point-in-time macro vintages" : "Latest-revised macro history"],
    [methodology.availability_aligned, methodology.availability_aligned ? "Release-calendar aligned" : "Period-lag approximation"],
    [methodology.regime_assignment === "probabilistic", "Soft regime weights for return moments"],
    [methodology.transition_estimator === "hsmm_forward_backward_joint_posteriors", "HSMM joint-posterior transitions"],
    [!hsmmActive || methodology.hsmm_converged,
      hsmmActive && methodology.hsmm_converged
        ? `HSMM converged in ${Number(methodology.hsmm_iterations)} iterations`
        : hsmmActive ? "HSMM convergence limit reached" : "Return-state HMM selected"],
    [Number(methodology.parameter_draws) > 0, `${Number(methodology.parameter_draws) || 0} parameter recalibrations`],
    [Boolean(methodology.joint_macro), "Joint macro/market paths"],
    [methodology.macro_model === "bvar_ensemble", "Bayesian VAR with rolling stability blend"],
    [["bootstrap", "per_path"].includes(methodology.macro_parameter_uncertainty_mode), methodology.macro_parameter_uncertainty_mode === "bootstrap"
      ? "Macro parameters recalibrated once per bootstrap draw" : "Macro-parameter posterior draws"],
    [methodology.calibrate_dependence && methodology.dependence_fit?.status === "fitted",
      methodology.calibrate_dependence && methodology.dependence_fit?.status === "fitted"
        ? `${(methodology.volatility_model || "garch").toUpperCase()}/ADCC estimated by constrained QML` : "Manual or short-history dependence coefficients"],
    [Boolean(methodology.hyperparameter_selection), methodology.hyperparameter_selection
      ? `Mean prior: ${methodology.hyperparameter_selection.selected_parameters.mean_prior_strength}; duration prior: ${methodology.hyperparameter_selection.selected_parameters.duration_prior_strength ?? methodology.duration_prior_strength ?? 8}; separate final holdout`
      : "Hyperparameter selection not performed"],
    [Boolean(methodology.structural_returns), "Structural asset-class priors"],
    [Boolean(methodology.economic_returns), "Experimental economic return anchors / yield channel"],
    [Boolean(methodology.state_dependent_liquidity), "Regime-dependent trading costs"],
    [methodology.rate_model === "joint_macro_path", "Stochastic policy-rate paths"],
    [Boolean(methodology.dynamic_correlation), "Asymmetric dynamic dependence"],
    [validationAvailable && validation.advantage_mean > 0, validationAvailable
      ? (validation.advantage_mean > 0 ? "Beats unconditional MNTS benchmark" : "Unconditional MNTS benchmark not beaten")
      : "Validation unavailable"],
  ];
  const score = safeguards.filter(([passed]) => passed).length;
  const scoreEl = $("methodology-score");
  scoreEl.textContent = `${score}/${safeguards.length} safeguards`;
  scoreEl.dataset.level = score >= 6 ? "strong" : score >= 4 ? "mixed" : "weak";
  $("methodology-badges").innerHTML = safeguards.map(([passed, label]) =>
    `<span class="methodology-badge ${passed ? "integrity-good" : "integrity-warn"}">${passed ? "✓" : "!"} ${escapeHtml(label)}</span>`
  ).join("");
}

function renderPersistence(data) { // Render persistence.
  const persistence = data.persistence;
  $("persistence-panel").classList.toggle("hidden", !persistence);
  if (!persistence) return;
  const validation = data.validation?.summary || {};
  const low = Boolean(
    persistence.low_persistence_warning || Number(validation.actual_switches_per_decade || 0) > 24
  );
  const status = $("persistence-status");
  status.textContent = low ? "Review persistence" : "Persistence calibrated";
  status.classList.toggle("integrity-warn", low);
  const metrics = [
    ["Expected switches / decade", fmt(persistence.expected_switches_per_decade, 1)],
    ["Simulated switches / decade", fmt(persistence.simulated_switches_per_decade, 1)],
    ["OOS observed switches / decade", fmt(validation.actual_switches_per_decade, 1)],
    ["Months between switches", fmt(persistence.expected_months_between_switches, 1)],
  ];
  $("persistence-summary").innerHTML = metrics.map(([label, value]) =>
    `<div class="metric"><div class="label">${escapeHtml(label)}</div><div class="value">${escapeHtml(value)}</div></div>`
  ).join("");
  renderTable("persistence-table", {
    columns: ["State", "Expected months", "Historical median", "Historical mean", "Episodes"],
    rows: (persistence.states || []).map((state) => [
      state.label,
      fmt(state.expected_months, 1),
      state.historical_median_months == null ? "—" : fmt(state.historical_median_months, 1),
      state.historical_mean_months == null ? "—" : fmt(state.historical_mean_months, 1),
      state.historical_episodes,
    ]),
  });
  const warning = $("persistence-warning");
  warning.classList.toggle("hidden", !low);
  warning.textContent = low
    ? "Persistence is unusually low. Review the macro smoothing, hysteresis, confirmation, or minimum-duration settings."
    : "";
}

function renderParameterUncertainty(data) { // Render parameter uncertainty.
  const uncertainty = data.parameter_uncertainty;
  $("parameter-uncertainty-card").classList.toggle("hidden", !uncertainty);
  if (!uncertainty) return;
  const convergence = data.parameter_convergence;
  const statusLabels = {
    insufficient_models: "Too few parameter models to assess precision",
    insufficient_paths: "Too few paths per parameter model to assess precision",
    unstable: "Parameter sampling error exceeds the precision targets",
    within_tolerance: "Outer parameter sampling error is within the tested tolerances",
  };
  const precision = convergence?.metrics;
  $("parameter-convergence").textContent = convergence
    ? `${statusLabels[convergence.status] || "Precision not assessed"}. ` +
      `${convergence.parameter_models} models. ` +
      `95% Monte Carlo interval for terminal median: ${formatMetricValue("p50", precision.terminal_median.mc_interval_95[0], data.currency)}–${formatMetricValue("p50", precision.terminal_median.mc_interval_95[1], data.currency)}; ` +
      `for the drawdown P95: ${pct(precision.drawdown_p95.mc_interval_95[0], 1)}–${pct(precision.drawdown_p95.mc_interval_95[1], 1)}. ` +
      "These measure simulation precision, not the range of investment outcomes. Check other parameter and path seeds too."
    : "Parameter-ensemble precision has not been assessed.";
  const definitions = [
    ["annualized_return", "Annualized return", "percent"],
    ["annualized_volatility", "Annualized volatility", "percent"],
    ["average_persistence", "Average persistence", "percent"],
    ["terminal_median", "Terminal median", "currency"],
  ];
  $("parameter-bands").innerHTML = definitions.map(([key, label, kind]) => {
    const band = uncertainty.bands[key];
    if (!band) return "";
    const formatter = kind === "percent"
      ? (value) => pct(value, 1)
      : (value) => formatMetricValue("p50", value, data.currency);
    return `<div class="uncertainty-item"><span>${escapeHtml(label)}</span><strong>${formatter(band.median)}</strong>` +
      `<small>P05 ${formatter(band.p05)} · P95 ${formatter(band.p95)}</small></div>`;
  }).join("");
}

function renderMacroPaths(data) { // Render macro paths.
  const macro = data.macro_paths;
  $("macro-path-card").classList.toggle("hidden", !macro);
  const grid = $("macro-path-grid");
  grid.innerHTML = "";
  if (!macro) return;
  Object.entries(macro.series || {}).forEach(([name, series]) => {
    const card = document.createElement("div");
    card.className = "card";
    const heading = document.createElement("h4");
    heading.textContent = name === "interest_rate" ? "Short rate (Fed funds)" : name;
    const chart = document.createElement("div");
    chart.className = "chart";
    card.append(heading, chart);
    grid.appendChild(card);
    lineChart(chart, macro.periods, [
      { name: "P05", color: "#f97316", values: series.p05 },
      { name: "Median", color: "#3b82f6", values: series.median },
      { name: "P95", color: "#10b981", values: series.p95 },
    ]);
  });
}

function renderRegimeProbabilities(data) { // Render regime probabilities.
  const probabilities = (data.regime_probabilities || []).filter((item) => item.probability > 0);
  $("probability-panel").classList.toggle("hidden", probabilities.length === 0);
  if (!probabilities.length) return;
  barChart($("chart-regime-probabilities"), probabilities.map((item, index) => ({
    label: item.label,
    value: item.probability,
    color: colorForState(item.state, index),
  })), { digits: 3 });
}

function escapeHtml(text) { // Handle escape html.
  return String(text).replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
}

function fmtNumber(value) { // Format fmt number for display.
  return typeof value === "number" ? (Math.abs(value) >= 1000 ? value.toFixed(0) : value.toFixed(4)) : value;
}

const STATE_PALETTE = ["#3b82f6", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6", "#06b6d4", "#ec4899", "#84cc16"];

function labelForState(state) { // Handle label for state.
  if (REGIME_NAMES[state]) return REGIME_NAMES[state];
  if (String(state).startsWith("state_")) return `Regime ${String(state).slice(6)}`;
  return String(state);
}

function regimeNameToState(name) { // Handle regime name to state.
  return REGIME_ORDER.find((state) => REGIME_NAMES[state] === name) || null;
}

function colorForState(state, index = 0) { // Handle color for state.
  return REGIME_COLORS[state] || STATE_PALETTE[index % STATE_PALETTE.length];
}

function colorForLabel(label, index = 0) { // Handle color for label.
  return colorForState(regimeNameToState(label), index);
}

function renderMetricGrid(containerId, fields, data) { // Render metric grid.
  const grid = $(containerId);
  grid.innerHTML = "";
  fields.forEach(([key, label]) => {
    const card = document.createElement("div");
    card.className = "metric";
    const valueEl = document.createElement("div");
    valueEl.className = "value";
    card.appendChild(Object.assign(document.createElement("div"), { className: "label", textContent: label }));
    card.appendChild(valueEl);
    grid.appendChild(card);
    animateMetric(valueEl, data.summary[key], key, data.currency);
  });
}

const MONTH_ABBREV = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

function monthlyReturnColor(returnValue, maxAbs) { // Handle monthly return color.
  const intensity = Math.min(Math.abs(returnValue) / maxAbs, 1);
  const alpha = 0.10 + intensity * 0.72;
  if (returnValue >= 0) return `rgba(16, 185, 129, ${alpha.toFixed(3)})`;
  return `rgba(239, 68, 68, ${alpha.toFixed(3)})`;
}

function renderMonthlyCalendar(data) { // Render monthly calendar.
  const container = $("chart-monthly");
  container.innerHTML = "";
  const returns = data.monthly_returns || [];
  const startDate = data.start_date ? new Date(`${data.start_date}T00:00:00`) : null;
  if (!startDate || returns.length === 0) {
    container.innerHTML = "<p class='status'>No monthly data to display.</p>";
    return;
  }
  const byYear = {};
  returns.forEach((rate, index) => {
    const date = new Date(startDate.getFullYear(), startDate.getMonth() + index, 1);
    const year = date.getFullYear();
    if (!byYear[year]) byYear[year] = {};
    byYear[year][date.getMonth()] = rate;
  });
  const maxAbs = Math.max(...returns.map((rate) => Math.abs(rate)), 0.001);
  const years = Object.keys(byYear).sort();

  const table = document.createElement("table");
  table.className = "monthly-table";
  const head = document.createElement("thead");
  const headRow = document.createElement("tr");
  headRow.appendChild(document.createElement("th"));
  MONTH_ABBREV.forEach((month) => {
    const th = document.createElement("th");
    th.textContent = month;
    headRow.appendChild(th);
  });
  head.appendChild(headRow);
  table.appendChild(head);

  const body = document.createElement("tbody");
  years.forEach((year) => {
    const row = document.createElement("tr");
    const yearCell = document.createElement("td");
    yearCell.className = "monthly-year";
    yearCell.textContent = year;
    row.appendChild(yearCell);
    MONTH_ABBREV.forEach((_, monthIndex) => {
      const cell = document.createElement("td");
      const rate = byYear[year][monthIndex];
      if (rate !== undefined) {
        cell.style.background = monthlyReturnColor(rate, maxAbs);
        cell.textContent = (rate * 100).toFixed(1) + "%";
        cell.title = `${year}-${String(monthIndex + 1).padStart(2, "0")}: ${(rate * 100).toFixed(2)}%`;
      }
      row.appendChild(cell);
    });
    body.appendChild(row);
  });
  table.appendChild(body);
  container.appendChild(table);
}

const METRIC_EXPLORER_META = {
  terminal_wealth: { label: "Terminal wealth", kind: "currency", color: "#b8d0d6" },
  max_drawdown: { label: "Maximum monthly-close drawdown", kind: "percent", color: "#d97706" },
  annualized_return: { label: "Annualized return", kind: "percent", color: "#a8b79b" },
  geometric_annualized_return: { label: "CAGR", kind: "percent", color: "#8ca4aa" },
  annualized_volatility: { label: "Annualized volatility", kind: "percent", color: "#8ca4aa" },
  sharpe_ratio: { label: "Sharpe ratio", kind: "number", color: "#b8d0d6" },
};

function formatExplorerValue(value, kind, currency) { // Format explorer value for display.
  if (kind === "currency") return formatMetricValue("p50", value, currency);
  if (kind === "percent") return pct(value, 1);
  return fmt(value, 2);
}

function renderMetricExplorer(data) { // Render metric explorer.
  const select = $("metric-explorer-select");
  const render = () => { // Render the metric explorer.
    const key = select.value;
    const metric = data.metric_distributions?.[key];
    if (!metric) return;
    const meta = METRIC_EXPLORER_META[key];
    const summary = metric.summary;
    $("metric-distribution-stats").innerHTML = [
      ["P05", summary.p05], ["Median", summary.median], ["Mean", summary.mean], ["P95", summary.p95],
    ].map(([label, value]) => `<div><small>${label}</small><strong>${escapeHtml(formatExplorerValue(value, meta.kind, data.currency))}</strong></div>`).join("");
    histChart($("chart-metric-explorer"), metric.sample, 45, meta.label, meta.color);
  };
  select.onchange = render;
  render();
}

function renderRepresentativeScenarios(data) { // Render representative scenarios.
  const scenarios = data.representative_scenarios || [];
  const selector = $("path-selector");
  selector.innerHTML = "";
  const render = (scenario) => { // Render one representative scenario.
    selector.querySelectorAll("button").forEach((button) => {
      const selected = button.dataset.scenario === scenario.label;
      button.classList.toggle("active", selected);
      button.setAttribute("aria-pressed", String(selected));
    });
    $("path-caption").textContent = `${scenario.label.toUpperCase()} path · terminal ${formatMetricValue("p50", scenario.terminal, data.currency)}`;
    lineChart($("chart-scenario-path"), data.wealth.periods, [
      { name: scenario.label.toUpperCase(), color: "#b8d0d6", values: scenario.wealth },
    ]);
    timelineChart($("chart-scenario-regimes"), [
      { label: scenario.label.toUpperCase(), color: "#b8d0d6", states: scenario.regimes },
    ]);
  };
  scenarios.forEach((scenario) => {
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.scenario = scenario.label;
    button.textContent = scenario.label === "median" ? "Median" : scenario.label.toUpperCase();
    button.addEventListener("click", () => render(scenario));
    selector.appendChild(button);
  });
  const initial = scenarios.find((scenario) => scenario.label === "median") || scenarios[0];
  if (initial) render(initial);
}

function renderPlanningCharts(data) { // Render planning charts.
  const goal = data.goal_curve;
  if (goal?.targets?.length) {
    lineChart(
      $("chart-goal-probability"),
      goal.targets,
      [{ name: "Success probability", color: "#a78bfa", values: goal.success_probability }],
      {
        numericX: true,
        xLabel: "Target wealth",
        yLabel: "Probability",
        xFormatter: (value) => compactCurrency(value, data.currency),
        yFormatter: (value) => pct(value, 0),
        valueFormatter: (value) => pct(value, 1),
        tooltipTitle: (value) => `Target ${formatMetricValue("target_wealth", value, data.currency)}`,
      },
    );
  }

  const horizons = data.rolling_horizons;
  if (horizons?.months?.length) {
    bandChart(
      $("chart-rolling-horizon"),
      horizons.months,
      {
        low: horizons.p05,
        median: horizons.median,
        high: horizons.p95,
        color: "#6fa58c",
      },
      {
        numericX: true,
        xLabel: "Holding period",
        yLabel: "Annualized return",
        xFormatter: (months) => `${Number(months) / 12}y`,
        yFormatter: (value) => pct(value, 0),
        valueFormatter: (value) => pct(value, 1),
        tooltipTitle: (months) => `${Number(months) / 12}-year rolling windows`,
      },
    );
    const sampled = Number(horizons.sample_paths || 0) < Number(horizons.total_paths || 0);
    $("rolling-horizon-caption").textContent =
      `Annualized returns across every available rolling window${sampled ? ` using ${Number(horizons.sample_paths).toLocaleString()} representative paths` : ""}.`;
  }

  const drawdown = data.drawdown_fan;
  if (drawdown?.periods?.length) {
    bandChart(
      $("chart-drawdown-fan"),
      drawdown.periods,
      { low: drawdown.p05, median: drawdown.median, high: drawdown.p95, color: "#d77b72" },
      {
        xLabel: "Simulation month",
        yLabel: "Below peak",
        yFormatter: (value) => pct(value, 0),
        valueFormatter: (value) => pct(value, 1),
        bandLabels: ["P05 deeper", "Median", "P95 shallower"],
      },
    );
  }

  const episodes = data.drawdown_episodes;
  if (episodes) {
    scatterChart(
      $("chart-drawdown-episodes"),
      (episodes.points || []).map((point) => ({
        x: point.duration_months,
        y: point.depth,
        color: point.recovered ? "#6fa58c" : "#d97706",
        label: `Path ${Number(point.path) + 1}`,
        regime: point.recovered ? "Recovered" : "Still underwater",
      })),
      "Duration",
      "Maximum depth",
      [
        { label: "Recovered", color: "#6fa58c" },
        { label: "Still underwater", color: "#d97706" },
      ],
      {
        xFormatter: (value) => `${value.toFixed(0)}m`,
        yFormatter: (value) => pct(value, 0),
        xValueFormatter: (value) => `${value.toFixed(0)} months`,
        yValueFormatter: (value) => pct(value, 1),
      },
    );
    $("drawdown-episode-caption").textContent =
      `Each point is one drawdown episode from ${Number(episodes.source_paths || 0).toLocaleString()} representative paths${episodes.sampled ? "; the display is deterministically bounded" : ""}.`;
  }

  const recovery = data.recovery_required;
  if (recovery?.periods?.length) {
    bandChart(
      $("chart-recovery-required"),
      recovery.periods,
      { low: recovery.p05, median: recovery.median, high: recovery.p95, color: "#d7a86e" },
      {
        xLabel: "Simulation month",
        yLabel: "Required gain",
        yFormatter: (value) => pct(value, 0),
        valueFormatter: (value) => pct(value, 1),
      },
    );
    $("recovery-required-caption").textContent =
      `Gain required to regain the previous peak from the current drawdown${recovery.capped ? `; extreme values are capped at ${pct(recovery.cap, 0)} for readability` : ""}.`;
  }
}

function renderDecisionAnalytics(data) { // Render decision analytics.
  if (data.success) {
    lineChart($("chart-success"), data.success.periods, [
      { name: "Survival", color: "#a8b79b", values: data.success.survival },
      { name: "Preservation", color: "#b8d0d6", values: data.success.preservation },
      { name: "Profit", color: "#d7a86e", values: data.success.profit },
      { name: "Target", color: "#a78bfa", values: data.success.target },
    ]);
  }
  renderRepresentativeScenarios(data);
  renderMetricExplorer(data);
  renderPlanningCharts(data);
  const sequence = data.sequence_risk;
  $("sequence-risk-card").classList.toggle("hidden", !sequence);
  if (sequence) {
    $("sequence-risk-badge").textContent = `${pct(sequence.probability_negative_drag, 0)} negative drag`;
    $("sequence-risk-caption").textContent =
      `Median money-weighted return minus CAGR: ${sequence.median_drag >= 0 ? "+" : ""}${pct(sequence.median_drag, 2)}. ` +
      "Points below the equality relationship indicate that contribution timing reduced the investor's realized return.";
    scatterChart(
      $("chart-sequence-risk"),
      sequence.points.map((point) => ({ x: point.cagr, y: point.mwrr, color: point.drag < 0 ? "#d77b72" : "#6fa58c", label: `Drag ${pct(point.drag, 2)}`, regime: point.drag < 0 ? "Negative sequence drag" : "Positive sequence effect" })),
      "CAGR",
      "Money-weighted return",
      [
        { label: "Negative sequence drag", color: "#d77b72" },
        { label: "Positive sequence effect", color: "#6fa58c" },
      ],
    );
  }
}

function renderTaxYearReport(data) { // Render tax year report.
  const report = $("tax-year-report");
  const table = $("tax-year-table");
  if (!report || !table) return;
  const rows = Object.entries(data.taxes?.by_year || {}).sort(([left], [right]) => Number(left) - Number(right));
  report.classList.toggle("hidden", rows.length === 0);
  if (!rows.length) {
    table.innerHTML = "";
    return;
  }
  const fields = [
    ["investment_income_tax", "Income tax"],
    ["foreign_withholding_tax", "Foreign withholding"],
    ["capital_gains_tax", "Disposal liability"],
    ["managed_result_tax", "Managed-result tax"],
    ["deferred_tax_payment", "Deferred payment"],
    ["financial_transaction_tax", "Italian FTT"],
    ["stamp_duty", "Bollo"],
    ["ivafe", "IVAFE"],
    ["terminal_liquidation_tax", "Final liquidation"],
    ["expired_losses", "Expired losses"],
  ];
  const activeFields = fields.filter(([key]) => rows.some(([, values]) => Math.abs(Number(values[key] || 0)) > 1e-10));
  const headings = ["Tax year", ...activeFields.map(([, label]) => label)];
  table.innerHTML = `<table><thead><tr>${headings.map((heading) => `<th>${escapeHtml(heading)}</th>`).join("")}</tr></thead><tbody>${rows.map(([year, values]) => {
    const cells = [escapeHtml(year), ...activeFields.map(([key]) => escapeHtml(formatMetricValue(key, values[key] || 0, data.currency)))];
    return `<tr>${cells.map((cell, index) => `<td>${index ? cell : `<strong>${cell}</strong>`}</td>`).join("")}</tr>`;
  }).join("")}</tbody></table>`;
}

function renderRetirement(retirement, currency = state.results?.currency || "USD") { // Render retirement.
  if (!retirement?.enabled) {
    $("retirement-empty").classList.remove("hidden");
    $("retirement-content").classList.add("hidden");
    return;
  }
  $("retirement-empty").classList.add("hidden");
  $("retirement-content").classList.remove("hidden");
  const metrics = retirement.metrics || {};
  const metricItems = [
    ["Success probability", pct(metrics.success_probability || 0, 1)],
    ["Funded-spending ratio", pct(metrics.funded_spending_ratio || 0, 1)],
    ["Median real spending", formatCurrency(metrics.median_cumulative_real_spending || 0, currency)],
    ["Exhaustion probability", pct(metrics.probability_of_exhaustion || 0, 1)],
    ["Median first shortfall", metrics.median_first_shortfall_month ? `Month ${fmt(metrics.median_first_shortfall_month, 0)}` : "Never"],
    ["Terminal median", formatCurrency(metrics.terminal_median || 0, currency)],
    ["Chance of a cut", pct(metrics.probability_of_cut || 0, 1)],
    ["Chance of an increase", pct(metrics.probability_of_increase || 0, 1)],
  ];
  $("retirement-metrics").innerHTML = metricItems.map(([label, value]) => `<div class="metric"><span>${escapeHtml(label)}</span><strong>${escapeHtml(value)}</strong></div>`).join("");
  const policy = retirement.config?.policy?.type || retirement.config?.policy || "fixed";
  $("retirement-policy-badge").textContent = policy === "guyton_klinger" ? "Guyton–Klinger" : "Fixed real";
  lineChart($("chart-retirement-survival"), retirement.periods || [], [
    { name: "Fully funded", color: "#6fa58c", values: retirement.survival_probability || [] },
  ], { yFormatter: (value) => pct(value, 0), valueFormatter: (value) => pct(value, 1), yLabel: "Probability" });
  bandChart($("chart-retirement-spending"), retirement.periods || [], {
    low: retirement.funded_spending?.p05 || [],
    median: retirement.funded_spending?.median || [],
    high: retirement.funded_spending?.p95 || [],
    color: "#b8d0d6",
  }, { yLabel: "Real net spending", valueFormatter: (value) => formatCurrency(value, currency) });
  bandChart($("chart-retirement-cumulative"), retirement.periods || [], {
    low: retirement.cumulative_real_spending?.p05 || [],
    median: retirement.cumulative_real_spending?.median || [],
    high: retirement.cumulative_real_spending?.p95 || [],
    color: "#d7a86e",
  }, { yLabel: "Cumulative spending", valueFormatter: (value) => formatCurrency(value, currency) });

  const safe = retirement.safe_rate;
  $("safe-rate-report").classList.toggle("hidden", !safe);
  if (safe) {
    const selected = safe.policies?.[safe.selected_policy];
    $("safe-rate-value").textContent = selected?.display_rate || "—";
    $("safe-rate-caption").textContent = `${pct(selected?.probability || 0, 1)} estimated success; Wilson 95% interval ${pct(selected?.wilson_95?.[0] || 0, 1)}–${pct(selected?.wilson_95?.[1] || 0, 1)}. Target ${pct(safe.target_probability || 0, 0)}.`;
    const curve = selected?.curve || [];
    lineChart($("chart-safe-rate"), curve.map((row) => row.rate * 100), [
      { name: "Success probability", color: "#a78bfa", values: curve.map((row) => row.probability) },
      { name: "Target", color: "#d7a86e", values: curve.map(() => safe.target_probability), dash: "5 4" },
    ], { numericX: true, xLabel: "Initial withdrawal rate (%)", yLabel: "Probability", yFormatter: (value) => pct(value, 0), valueFormatter: (value) => pct(value, 1) });
  }

  const safePolicies = safe?.policies || {};
  const comparison = retirement.paired_comparison || [];
  $("retirement-comparison").innerHTML = comparison.length
    ? `<table><thead><tr><th>Policy</th><th>Success</th><th>Funded</th><th>Median spending</th><th>Terminal median</th><th>Safe rate</th></tr></thead><tbody>${comparison.map((row) => `<tr><td><strong>${row.policy === "guyton_klinger" ? "Guardrail" : "Fixed"}</strong></td><td>${pct(row.success_probability, 1)}</td><td>${pct(row.funded_spending_ratio, 1)}</td><td>${formatCurrency(row.median_real_spending, currency)}</td><td>${formatCurrency(row.terminal_median, currency)}</td><td>${safePolicies[row.policy]?.display_rate || "Run solver"}</td></tr>`).join("")}</tbody></table>`
    : '<p class="status">Run a manual analysis or safe-rate solver to compare policies.</p>';

  const taxRows = Object.entries(retirement.tax_by_year || {});
  $("retirement-tax-card").classList.toggle("hidden", !taxRows.length);
  if (taxRows.length) {
    $("retirement-tax-table").innerHTML = `<table><thead><tr><th>Year</th><th>Taxes</th><th>Gross sales</th><th>Net spending</th></tr></thead><tbody>${taxRows.map(([year, values]) => {
      const disposalTax = Number(values.deferred_tax_payment || 0) || Number(values.managed_result_tax || 0) || Number(values.capital_gains_tax || 0);
      const tax = disposalTax
        + Number(values.investment_income_tax || 0)
        + Number(values.foreign_withholding_tax || 0)
        + Number(values.financial_transaction_tax || 0)
        + Number(values.stamp_duty || 0)
        + Number(values.ivafe || 0)
        + Number(values.terminal_liquidation_tax || 0);
      return `<tr><td><strong>${escapeHtml(year)}</strong></td><td>${formatCurrency(tax, currency)}</td><td>${formatCurrency(values.gross_sales_for_spending || 0, currency)}</td><td>${formatCurrency(values.net_spending || 0, currency)}</td></tr>`;
    }).join("")}</tbody></table>`;
  }
}

function renderReturnLaws(comparison) {
  const card = $("return-law-card");
  card.classList.toggle("hidden", !comparison?.rows?.length);
  if (!comparison?.rows?.length) return;
  const asset = $("return-law-asset"), regime = $("return-law-state"), view = $("return-law-view");
  for (const [select, choices] of [[asset, comparison.assets], [regime, comparison.states]]) {
    const previous = select.value;
    select.replaceChildren(...choices.map((value) => new Option(value, value)));
    if (choices.includes(previous)) select.value = previous;
  }
  const draw = () => {
    const row = comparison.rows.find((r) => r.asset === asset.value && r.state === regime.value);
    if (!row) return;
    const cumulative = view.value === "cdf";
    const frequency = {M: "monthly", ME: "monthly", D: "daily", W: "weekly", Q: "quarterly", Y: "annual"}[comparison.frequency] || comparison.frequency;
    $("return-law-caption").textContent = `${comparison.samples.toLocaleString()} draws per law; ${frequency} log returns (%). Central 99.8% range of each law combined; full samples used for percentiles and cumulative probabilities.`;
    lineChart($("chart-return-laws"), cumulative ? row.cdf_x : row.x, [
      {name: "MNTS", values: row.mnts[view.value], color: "#3b82f6"},
      {name: "Student’s t (df = 5)", values: row.student_t[view.value], color: "#f97316"},
    ], {numericX: true, xLabel: "Log return (%)", yLabel: cumulative ? "Probability (%)" : "Density per percentage point",
        xFormatter: (v) => Number(v).toFixed(1), yFormatter: (v) => v.toFixed(cumulative ? 1 : 3)});
    $("return-law-stats").innerHTML = `<table><thead><tr><th>Law</th><th>P01</th><th>P05</th><th>Median</th><th>P95</th><th>P99</th><th>Chance of loss</th></tr></thead><tbody>${[["MNTS", row.mnts], ["Student’s t (df = 5)", row.student_t]].map(([label, law]) => `<tr><th>${label}</th>${[...law.quantiles, law.loss_probability].map((v) => `<td>${v.toFixed(2)}%</td>`).join("")}</tr>`).join("")}</tbody></table>`;
  };
  asset.onchange = draw; regime.onchange = draw; view.onchange = draw;
  draw();
}

function renderResults(data) { // Render results.
  $("intro").classList.add("hidden");
  ["growth", "returns", "drawdowns", "correlations", "monthly"].forEach((name) => {
    const content = $(`${name}-content`);
    if (content) content.classList.remove("hidden");
  });
  document.querySelectorAll(".results-empty").forEach((el) => el.classList.add("hidden"));
  renderScenarioChips(state.lastSimPayload, data);
  renderMethodologyReport(data);
  renderParameterUncertainty(data);
  renderPersistence(data);
  $("macro-chart-title").textContent = data.model_kind === "hmm" ? "HMM states / macro history" : "Macro quadrants";
  renderReturnLaws(data.return_law_comparison);
  renderMetricGrid("metric-grid", METRIC_FIELDS, data);
  renderMetricGrid("goal-metric-grid", GOAL_METRIC_FIELDS, data);
  const hasCashFlows = Number(data.summary.periodic_contribution || 0) > 0
    || Number(data.summary.periodic_withdrawal || 0) > 0
    || Boolean(data.retirement?.enabled);
  $("cash-flow-performance").classList.toggle("hidden", !hasCashFlows);
  if (hasCashFlows) {
    const flowFields = Number(data.summary.periodic_withdrawal || 0) > 0 || data.retirement?.enabled
      ? FLOW_METRIC_FIELDS
      : FLOW_METRIC_FIELDS.slice(0, 3);
    renderMetricGrid("flow-metric-grid", flowFields, data);
    $("cash-flow-performance").querySelector(".caption").textContent = data.retirement?.enabled
      ? "The Retirement tab reports path-specific real spending, funding success, guardrails, and paired-policy results. Performance remains time-weighted."
      : Number(data.summary.periodic_withdrawal || 0) > 0
      ? `Decumulation begins in month ${data.summary.withdrawal_start_period}. Performance remains time-weighted and excludes external cash-flow effects.`
      : "Annualized performance above is time-weighted and excludes external cash-flow effects. Terminal wealth still includes contributions.";
  }
  const costs = data.costs || {};
  const hasCosts = Number(costs.leverage_multiple || 1) > 1
    || Number(costs.weighted_expense_ratio || 0) > 0
    || Number(costs.taxes_paid || 0) > 0
    || state.lastSimPayload?.tax_country === "IT";
  $("cost-assumptions").classList.toggle("hidden", !hasCosts);
  if (hasCosts) renderMetricGrid("cost-metric-grid", COST_METRIC_FIELDS, { summary: costs, currency: data.currency });
  renderTaxYearReport(data);
  renderRetirement(data.retirement, data.currency);
  $("stale-results").classList.add("hidden");
  $("risk-caption").textContent =
    `${data.terms === "real" ? "Real (inflation-adjusted) | " : "Nominal | "}` +
    `Currency: ${data.currency} | ` +
    `Probability of loss: ${pct(data.summary.probability_of_loss)} | ` +
    `VaR (95%): ${formatMetricValue("var_95", data.summary.var_95, data.currency)} | ` +
    `Expected shortfall (95%): ${formatMetricValue("expected_shortfall_95", data.summary.expected_shortfall_95, data.currency)} | ` +
    `Worst max drawdown: ${pct(data.summary.max_drawdown_worst)}`;
  const riskFree = Number(state.lastSimPayload?.risk_free_rate || 0);
  $("performance-caption").textContent =
    `Time-weighted annualized return: ${pct(data.summary.annualized_return)} | ` +
    `Annualized volatility: ${pct(data.summary.annualized_volatility)} | ` +
    `Sharpe ratio (${fmt(riskFree, 2)}% risk-free): ${fmt(data.summary.sharpe_ratio, 2)} | ` +
    `Ulcer index: ${fmt(data.summary.ulcer_index_mean, 2)} (p95 ${fmt(data.summary.ulcer_index_p95, 2)}) | ` +
    `Terminal skew: ${fmt(data.summary.terminal_skewness, 2)} | ` +
    `Excess kurtosis: ${fmt(data.summary.terminal_kurtosis, 2)}`;

  const wealthSeries = [
    { name: "P05", color: "#f97316", values: data.wealth.p05 },
    { name: data.taxes?.enabled ? "After-tax median" : "Median", color: "#3b82f6", values: data.wealth.median },
    { name: "P95", color: "#10b981", values: data.wealth.p95 },
  ];
  const representativeMedian = data.representative_scenarios?.find((scenario) => scenario.label === "median");
  if (representativeMedian?.wealth?.length === data.wealth.periods.length) {
    wealthSeries.push({
      name: "One simulated path (median terminal)",
      color: "#7c3aed",
      values: representativeMedian.wealth,
      dash: "5 4",
      width: 1.8,
    });
  }
  if (data.taxes?.enabled && data.gross_wealth?.median) {
    wealthSeries.push({ name: "Before-tax median", color: "#94a3b8", values: data.gross_wealth.median, dash: "6 4" });
  }
  lineChart($("chart-wealth"), data.wealth.periods, wealthSeries);
  histChart($("chart-terminal"), data.terminal);
  histChart($("chart-drawdowns"), data.drawdowns, 45, "Maximum monthly-close drawdown", "#f97316");
  timelineChart($("chart-timeline"), [
    { label: "P05", color: "#f97316", states: data.regime_timelines.p05 },
    { label: "Median", color: "#3b82f6", states: data.regime_timelines.median },
    { label: "P95", color: "#10b981", states: data.regime_timelines.p95 },
  ]);
  barChart($("chart-regime-mix"), data.regime_mix.map((item) => ({
    label: item.label,
    value: item.share,
    color: colorForLabel(item.label, data.regime_mix.indexOf(item)),
  })), { digits: 3 });
  const macroLabels = [...new Set(data.macro_scatter.map((point) => point.regime))];
  scatterChart(
    $("chart-macro"),
    data.macro_scatter.map((p) => ({
      x: p.growth,
      y: p.inflation,
      color: colorForLabel(p.regime, macroLabels.indexOf(p.regime)),
      label: p.date,
      regime: p.regime,
    })),
    "Growth",
    "Inflation",
    macroLabels.map((label, index) => ({ label, color: colorForLabel(label, index) }))
  );
  heatmap($("chart-transition"), data.transition.labels, data.transition.values, [0, 1], "From / To");
  barChart($("chart-observations"), Object.entries(data.observations).map(([label, value]) => ({
    label,
    value,
    color: colorForLabel(label, Object.keys(data.observations).indexOf(label)),
  })), { digits: 0 });

  const regimeSelect = $("correlation-regime");
  regimeSelect.innerHTML = "";
  Object.keys(data.correlations).forEach((label) => {
    const option = document.createElement("option");
    option.value = label;
    option.textContent = label;
    regimeSelect.appendChild(option);
  });
  const drawCorrelation = () => { // Draw the correlation matrix chart.
    const label = regimeSelect.value;
    const corr = data.correlations[label];
    const correlationLabel = data.methodology?.economic_returns?.assumptions?.rate_stress
      ? `${label} — residual return correlations (yield effects excluded)` : label;
    heatmap($("chart-correlation"), corr.labels, corr.values, [-1, 1], correlationLabel);
  };
  regimeSelect.addEventListener("change", drawCorrelation);
  drawCorrelation();

  renderMonthlyCalendar(data);
  renderMacroPaths(data);
  renderRegimeProbabilities(data);
  renderDecisionAnalytics(data);
  initializeResearchLab();
  $("lab-empty").classList.add("hidden");
  $("lab-content").classList.remove("hidden");

  const diagnostics = data.diagnostics;
  $("diagnostics-table").innerHTML = "<table><thead><tr>" + diagnostics.columns.map((c) => `<th>${escapeHtml(c)}</th>`).join("") + "</tr></thead><tbody>" +
    diagnostics.rows.map((row) => "<tr>" + row.map((value) => `<td>${escapeHtml(fmtNumber(value))}</td>`).join("") + "</tr>").join("") + "</tbody></table>";
  $("warnings-box").textContent = data.warnings.length ? data.warnings.join("\n") : "";
  const validation = data.validation;
  $("validation-panel").classList.toggle("hidden", !validation);
  if (validation) {
    const summary = validation.summary;
    $("validation-summary").textContent =
      `MNTS energy-score advantage: ${summary.advantage_mean > 0 ? "+" : ""}${fmt(summary.advantage_mean, 4)}/period · ` +
      `HAC t-stat: ${fmt(summary.dm_t_statistic, 2)} · ` +
      `Brier: ${fmt(summary.regime_brier_score, 3)} vs ${fmt(summary.benchmark_brier_score, 3)} benchmark · ` +
      `Switches/decade: ${fmt(summary.predicted_switches_per_decade, 1)} predicted vs ${fmt(summary.actual_switches_per_decade, 1)} observed · ` +
      `Duration log score: ${fmt(summary.duration_log_score_mean, 3)} · ` +
      `VaR breaches: ${pct(summary.var_95_breach_rate)} · ${summary.splits} splits.`;
    const pathMetadata = validation.metadata || {};
    $("validation-path-summary").textContent = pathMetadata.forecast_engine
      ? `${pathMetadata.paths_per_origin} production paths per historical origin. ` +
        "Lower CRPS, energy and variogram scores are better; positive advantage beats the iid MNTS benchmark. " +
        "90% coverage should approach 90% across many origins. Windows overlap; non-overlapping counts show the limited horizon evidence. " +
        (pathMetadata.real_wealth_outcome_basis === "observed_price_index"
          ? "Real wealth is checked against observed CPI where complete."
          : "Real-wealth checks need observed CPI levels; they are unavailable for this input.")
      : "";
    const horizonTable = validation.horizon_summary || { columns: [], rows: [] };
    const horizonColumns = [
      "horizon_months", "origins", "nonoverlapping_origins", "energy_advantage",
      "marginal_crps", "variogram_score", "portfolio_crps_advantage",
      "portfolio_return_coverage_90", "wealth_crps", "wealth_coverage_90",
      "drawdown_crps", "joint_loss_brier", "inflation_crps", "cumulative_inflation_crps", "real_wealth_crps",
      "real_wealth_coverage_90", "real_wealth_crps_count",
    ];
    const horizonIndexes = horizonColumns.map((column) => horizonTable.columns.indexOf(column)).filter((i) => i >= 0);
    const horizonLabels = {
      horizon_months: "Months", origins: "Origins", nonoverlapping_origins: "Non-overlapping windows",
      energy_advantage: "Energy advantage", marginal_crps: "Asset CRPS", variogram_score: "Variogram score",
      portfolio_crps_advantage: "Return CRPS advantage", portfolio_return_coverage_90: "Return 90% coverage",
      wealth_crps: "Wealth CRPS", wealth_coverage_90: "Wealth 90% coverage", drawdown_crps: "Drawdown CRPS",
      joint_loss_brier: "Joint loss Brier", inflation_crps: "Annual inflation CRPS",
      cumulative_inflation_crps: "Cumulative inflation CRPS", real_wealth_crps: "Real wealth CRPS",
      real_wealth_coverage_90: "Real wealth 90% coverage", real_wealth_crps_count: "CPI-complete origins",
    };
    renderTable("validation-horizons", {
      columns: horizonIndexes.map((i) => horizonLabels[horizonTable.columns[i]]),
      rows: horizonTable.rows.map((row) => horizonIndexes.map((i) =>
        row[i] != null && horizonTable.columns[i].endsWith("_coverage_90") ? pct(row[i]) : row[i])),
    });
    const preferredColumns = [
      "date", "actual_state", "predicted_state", "actual_switch",
      "predicted_switch_probability", "transition_brier_score",
      "transition_log_score", "current_regime_age", "completed_duration",
      "duration_log_score", "vintage_expected_duration",
    ];
    const indexes = preferredColumns
      .map((column) => validation.columns.indexOf(column))
      .filter((index) => index >= 0);
    renderTable("validation-table", {
      columns: indexes.map((index) => validation.columns[index]),
      rows: validation.rows.map((row) => indexes.map((index) => row[index])),
    });
  }
  state.diagnostics = diagnostics;
  $("diagnostics-empty").classList.add("hidden");
  $("diagnostics-content").classList.remove("hidden");
}

/* ---------- Handlers ---------- */

async function onLoad({ preset = null } = {}) { // Handle load.
  const message = $("load-message");
  showOverlay("Loading market data...");
  try {
    const payload = await gatherLoadPayload();
    await fillCsvPayload(payload);
    const data = await postJSON("/api/load", payload);
    const portfolio = preset ? resolvePreset(preset, data.tickers) : state.pendingPortfolio
      || (state.loadResult ? { selected: selectedTickers(), weights: gatherWeights() } : null);
    if (portfolio?.missing?.length) {
      throw new Error(`Missing portfolio assets: ${portfolio.missing.join(", ")}.`);
    }
    state.loadPayload = payload;
    state.results = null;
    state.lastSimPayload = null;
    state.loadResult = data;
    setStatus(message, data.message);
    renderTickerChecklist(data.tickers, data.default_tickers);
    state.weights = {};
    if (portfolio) {
      const selected = new Set(portfolio.selected || []);
      document.querySelectorAll("#ticker-list input[type='checkbox']").forEach((checkbox) => {
        checkbox.checked = selected.has(checkbox.value);
      });
      state.weights = { ...portfolio.weights };
      state.pendingPortfolio = null;
    }
    assetColors = {};
    renderWeightEditor();
    renderTables(data);
    renderCoverage(data.coverage);
    const timing = data.data_timing || {};
    const timingStatus = $("data-timing-status");
    timingStatus.className = `data-timing-status ${timing.point_in_time ? "timing-good" : "timing-warning"}`;
    timingStatus.textContent = timing.point_in_time
      ? "✓ Point-in-time values aligned by historical availability date."
      : "! Latest-revised values: the configured release lag reduces timing bias but cannot remove revision look-ahead.";
    const macroLag = $("macro-lag");
    if (timing.availability_aligned) {
      if (!macroLag.disabled) macroLag.dataset.previousValue = macroLag.value;
      macroLag.value = "0";
      macroLag.disabled = true;
      $("macro-lag-hint").textContent = "Release dates are explicit, so no additional period lag is applied.";
    } else {
      macroLag.disabled = false;
      if (macroLag.dataset.previousValue) macroLag.value = macroLag.dataset.previousValue;
      $("macro-lag-hint").textContent = "Use one period with latest-revised data; availability-dated data uses its actual release calendar.";
    }
    renderSyntheticReport(data.synthetic);
    populatePresets(data.presets);
    $("portfolio-status").textContent = `${data.tickers.length} tickers available. Toggle assets and set weights.`;
    $("data-empty").classList.add("hidden");
    $("data-content").classList.remove("hidden");
    switchTab("tab-data");
    updateGuide();
    return data;
  } catch (error) {
    setStatus(message, error.message, true);
    return null;
  } finally {
    hideOverlay();
  }
}

function gatherSimPayload() { // Collect sim payload.
  return {
    ...state.loadPayload,
    ...gatherScenario(),
    selected_tickers: selectedTickers(),
    weights: gatherWeights(),
  };
}

async function onRun() { // Handle run.
  const message = $("run-message");
  const button = $("run-btn");
  button.disabled = true;
  showOverlay(
    "Running analysis...",
    `${Number($("paths").value).toLocaleString()} paths · ${Number($("periods").value)} months`,
  );
  try {
    if ($("decumulation-enabled").checked && $("decumulation-mode").value === "safe_rate") {
      throw new Error("Safe-rate mode runs only with Calculate safe rate. Switch to Manual for a quick analysis.");
    }
    const currentLoadPayload = gatherLoadPayload();
    await fillCsvPayload(currentLoadPayload);
    const dataInputsChanged = JSON.stringify(currentLoadPayload) !== JSON.stringify(state.loadPayload);
    if (!state.loadResult || dataInputsChanged) {
      if (!await onLoad()) return;
      showOverlay(
        "Running analysis...",
        `${Number($("paths").value).toLocaleString()} paths · ${Number($("periods").value)} months`,
      );
    }
    const payload = gatherSimPayload();
    const data = await postJSON("/api/simulate", payload, jobContext("simulation"));
    state.lastSimPayload = payload;
    state.results = data;
    updateGuide();
    setStatus(message, data.message);
    notify("Analysis complete", "success");
    renderResults(data);
    switchTab("tab-growth");
    requestAnimationFrame(focusResults);
  } catch (error) {
    setStatus(message, error.message, true);
    notify(error.message, "error");
  } finally {
    hideOverlay();
    updateRunAvailability();
  }
}

async function onSafeRate() { // Handle safe rate.
  const message = $("run-message");
  const button = $("safe-rate-btn");
  button.disabled = true;
  showOverlay(
    "Calculating safe rate...",
    "Calibrating once, then comparing fixed and guardrail spending on identical market paths",
  );
  try {
    const errors = validateScenario();
    if (errors.length) throw new Error(errors[0]);
    if (!$("decumulation-enabled").checked || $("decumulation-mode").value !== "safe_rate") {
      throw new Error("Enable decumulation and select Calculate safe rate first.");
    }
    const currentLoadPayload = gatherLoadPayload();
    await fillCsvPayload(currentLoadPayload);
    const dataInputsChanged = JSON.stringify(currentLoadPayload) !== JSON.stringify(state.loadPayload);
    if (!state.loadResult || dataInputsChanged) {
      if (!await onLoad()) return;
      showOverlay("Calculating safe rate...", "Reusing one calibrated set of market paths for both policies");
    }
    const payload = gatherSimPayload();
    const data = await postJSON("/api/safe-rate", payload, jobContext("safe-rate"));
    state.lastSimPayload = payload;
    state.safeRateResults = data;
    if (state.results) state.results.retirement = data.retirement;
    setStatus(message, data.message);
    renderRetirement(data.retirement, state.results?.currency || payload.base_currency);
    notify("Safe-rate analysis complete", "success");
    switchTab("tab-retirement");
    requestAnimationFrame(focusResults);
  } catch (error) {
    setStatus(message, error.message, true);
    notify(error.message, "error");
  } finally {
    hideOverlay();
    updateWithdrawalStartControl();
  }
}

function exportReady(result) {
  if (!result) {
    notify("Run a simulation first.", "error");
    return false;
  }
  if (state.lastSimPayload && JSON.stringify(gatherSimPayload()) !== JSON.stringify(state.lastSimPayload)) {
    notify("Run the current inputs before exporting results.", "error");
    return false;
  }
  return true;
}

function onDownloadSummary() { // Handle download summary.
  if (!exportReady(state.results)) return;
  downloadCSV("risk_summary.csv", toCSV(["metric", "value"], Object.entries(state.results.summary)));
  notify("Risk summary downloaded", "success");
}

function onDownloadDiagnostics() { // Handle download diagnostics.
  if (!exportReady(state.diagnostics)) return;
  downloadCSV("calibration_diagnostics.csv", toCSV(state.diagnostics.columns, state.diagnostics.rows));
  notify("Diagnostics downloaded", "success");
}

async function onDownloadWealth() { // Handle download wealth.
  if (!exportReady(state.lastSimPayload)) return;
  showOverlay("Exporting sampled paths...", "Replaying the original seeded path chunk and retaining up to 1,000 paths");
  try {
    const data = await postJSON("/api/wealth", { ...state.lastSimPayload, export_paths: 1000 });
    downloadCSV("wealth_paths_sample.csv", data.csv);
    const qualifier = data.sampled ? ` sampled from ${data.requested_paths.toLocaleString()}` : "";
    notify(`${data.exported_paths.toLocaleString()} wealth paths downloaded${qualifier}`, "success");
  } catch (error) {
    notify(error.message, "error");
  } finally {
    hideOverlay();
  }
}

/* ---------- Settings persistence ---------- */

const CONTROL_IDS = [
  "yahoo-tickers", "yahoo-start", "yahoo-end", "yahoo-proxies", "synthetic-seed",
  "synthetic-method", "synthetic-categories", "macro-vintage",
  "csv-growth", "csv-inflation", "csv-rate", "base-currency", "currency-map", "corr-blend",
  "growth-threshold", "growth-fixed", "inflation-threshold", "inflation-fixed",
  "macro-lag", "transition-uncertainty", "periods", "paths", "workers", "seed",
  "rebalance", "cost-bps", "contribution", "contribution-allocation", "withdrawal", "withdrawal-start-period",
  "decumulation-mode", "decumulation-policy", "decumulation-objective", "decumulation-target",
  "decumulation-bequest", "decumulation-inflation", "guardrail-upper", "guardrail-lower",
  "guardrail-adjustment", "guardrail-floor", "guardrail-ceiling",
  "initial-value", "target-wealth",
  "risk-free", "annual-inflation", "expense-ratios", "leverage-multiple", "financing-rate",
  "financing-inflation-sensitivity", "maintenance-margin",
  "tax-country", "tax-regime", "italy-wealth-tax",
  "italy-wealth-tax-mode", "tax-start-date",
  "volatility-model", "model-kind", "hmm-states", "threshold-window", "duration-model", "min-regime-duration",
  "regime-temperature", "regime-smoothing-window", "regime-hysteresis",
  "regime-confirmation-periods", "duration-prior-strength", "mean-prior-strength",
  "parameter-draws", "parameter-block-size", "parameter-seed",
  "economic-extra", "economic-yield-model", "economic-equity-mode", "economic-macro-stress", "equity-real-anchor", "economic-inflation-anchor", "economic-anchor-strength", "equity-rate-duration", "economic-yield-column",
  "macro-transition-weight", "macro-model", "asset-classes", "asset-durations", "asset-income-yields",
  "dcc-alpha", "dcc-beta", "dcc-asymmetry",
];

const CHECKBOX_CONTROLS = Object.entries({
  csvMonthly: "csv-monthly",
  longHistory: "long-history",
  useCorr: "use-corr-override",
  garch: "garch",
  walkForward: "walk-forward",
  probabilisticRegimes: "probabilistic-regimes",
  jointMacro: "joint-macro",
  dynamicCorrelation: "dynamic-correlation",
  taxTerminalLiquidation: "tax-terminal-liquidation",
  taxWrapperBenchmark: "tax-wrapper-benchmark",
  macroParameterUncertainty: "macro-parameter-uncertainty",
  structuralReturns: "structural-returns",
  economicReturns: "economic-returns",
  economicAnchors: "economic-anchors",
  economicRateStress: "economic-rate-stress",
  stateDependentLiquidity: "state-dependent-liquidity",
  decumulationEnabled: "decumulation-enabled",
});

function saveControls() { // Handle save controls.
  syncDecumulationFromRows();
  const data = { schemaVersion: 14 };
  CONTROL_IDS.forEach((id) => {
    const el = $(id);
    if (el) data[id] = el.value;
  });
  data.synthetic = Array.from(document.querySelectorAll('#synthetic-options input[type="checkbox"]:checked')).map((el) => el.value);
  data.csvEnabled = $("csv-enabled").checked;
  CHECKBOX_CONTROLS.forEach(([key, id]) => { data[key] = $(id).checked; });
  data.decumulation = JSON.parse(JSON.stringify(state.decumulation));
  data.guardrailSkipInflation = $("guardrail-skip-inflation").checked;
  data.taxMetadata = state.taxMetadata;
  data.corrTargets = gatherCorrelationTargets();
  localStorage.setItem("mcq-controls", JSON.stringify(data));
}

function applyControlSnapshot(data) { // Handle apply control snapshot.
  CONTROL_IDS.forEach((id) => {
    const el = $(id);
    if (el && data[id] !== undefined) el.value = data[id];
  });
  if (data.csvEnabled !== undefined) $("csv-enabled").checked = data.csvEnabled;
  document.querySelectorAll("#synthetic-options input[type='checkbox']").forEach((checkbox) => {
    checkbox.checked = (data.synthetic || []).includes(checkbox.value);
  });
  CHECKBOX_CONTROLS.forEach(([key, id]) => {
    if (data[key] !== undefined) $(id).checked = data[key];
  });
  if (data.decumulation) state.decumulation = data.decumulation;
  if (data.guardrailSkipInflation !== undefined) $("guardrail-skip-inflation").checked = data.guardrailSkipInflation;
  if (data.taxMetadata) state.taxMetadata = data.taxMetadata;
  document.querySelectorAll("#corr-sliders input[type='range']").forEach((slider) => {
    if (data.corrTargets && data.corrTargets[slider.dataset.state] !== undefined) slider.value = data.corrTargets[slider.dataset.state];
  });
  if (data.selected && data.weights) {
    state.pendingPortfolio = { selected: data.selected, weights: data.weights };
  }
}

function restoreControls() { // Handle restore controls.
  try {
    const raw = localStorage.getItem("mcq-controls");
    if (raw) {
      const data = JSON.parse(raw);
      if (!data.schemaVersion && String(data.paths) === "10000" && String(data.periods) === "120") {
        data.paths = "100000";
      }
      if (Number(data.schemaVersion || 0) < 3 && String(data.paths) === "100000" && String(data.periods) === "60") {
        data.periods = "120";
      }
      if (Number(data.schemaVersion || 0) < 4 && String(data["min-regime-duration"]) === "3") {
        data["min-regime-duration"] = "5";
      }
      if (Number(data.schemaVersion || 0) < 6 && String(data.workers) === "1") {
        data.workers = "";
      }
      if (Number(data.schemaVersion || 0) < 7) {
        const legacyTaxRegime = String(data["tax-regime"] || "none");
        data["tax-country"] = legacyTaxRegime === "italy_administered" ? "IT" : "none";
        data["tax-regime"] = "italy_administered";
      }
      if (Number(data.schemaVersion || 0) < 12 && data.taxMetadata) {
        Object.values(data.taxMetadata).forEach((metadata) => {
          if (!metadata) return;
          metadata.annual_income_yield = 0;
          metadata.foreign_withholding_rate = 0;
          metadata.foreign_tax_credit_rate = 0;
        });
      }
      if (Number(data.schemaVersion || 0) < 13) {
        data.decumulationEnabled = Number(data.withdrawal || 0) > 0;
      }
      if (Number(data.schemaVersion || 0) < 14) {
        const legacyWithdrawal = Number(data.withdrawal || 0);
        const start = Math.max(1, Number(data["withdrawal-start-period"] || 1));
        const periods = Math.max(start, Number(data.periods || 120));
        data.decumulation = {
          phases: legacyWithdrawal > 0 ? [{
            start_month: start,
            end_month: periods,
            frequency: "monthly",
            annual_real_amount: legacyWithdrawal * 12,
            spending_multiplier: 1,
          }] : [],
          events: [],
        };
        data["decumulation-mode"] = "manual";
        data["decumulation-policy"] = "fixed";
      }
      applyControlSnapshot(data);
    }
  } catch (error) {
    // ignore corrupted saved settings
  }
}

/* ---------- Theme ---------- */

function applyTheme(theme) { // Handle apply theme.
  document.body.classList.toggle("light", theme === "light");
  $("theme-toggle").textContent = theme === "light" ? "Dark theme" : "Light theme";
  localStorage.setItem("mcq-theme", theme);
}

function toggleTheme() { // Update the interface for toggle theme.
  const next = document.body.classList.contains("light") ? "dark" : "light";
  applyTheme(next);
}

/* ---------- Convenience actions ---------- */

function equalizeWeights() { // Handle equalize weights.
  const selected = selectedTickers();
  if (!selected.length) {
    notify("Select at least one ticker first.", "error");
    return;
  }
  const weight = 100 / selected.length;
  selected.forEach((ticker) => { state.weights[ticker] = weight; });
  renderWeightEditor();
  notify("Weights equalized", "success");
}

function resetControls() { // Handle reset controls.
  localStorage.removeItem("mcq-controls");
  location.reload();
}

function onDownloadJson() { // Handle download json.
  if (!exportReady(state.results)) return;
  downloadFile("results.json", JSON.stringify(state.results, null, 2), "application/json;charset=utf-8");
  notify("Results downloaded", "success");
}

/* ---------- Research lab ---------- */

const LAB_PRESETS = {
  balanced: { SPY: 60, IEF: 30, GLD: 10 },
  defensive: { SPY: 30, IEF: 50, GLD: 20 },
  growth: { SPY: 80, IEF: 10, GLD: 10 },
};

function tickerBase(ticker) { // Handle ticker base.
  return String(ticker).replace(/_SIM$/, "").replace(/SIM$/, "");
}

function setLabPreset(name) { // Handle set lab preset.
  const tickers = selectedTickers();
  const weights = {};
  if (name === "equal") {
    const equal = tickers.length ? 100 / tickers.length : 0;
    tickers.forEach((ticker) => { weights[ticker] = equal; });
  } else {
    const preset = LAB_PRESETS[name] || LAB_PRESETS.balanced;
    tickers.forEach((ticker) => { weights[ticker] = preset[tickerBase(ticker)] || 0; });
    const total = Object.values(weights).reduce((sum, value) => sum + value, 0);
    if (!total && tickers.length) {
      tickers.forEach((ticker) => { weights[ticker] = 100 / tickers.length; });
    }
  }
  state.labWeights = weights;
  document.querySelectorAll(".lab-preset").forEach((button) => button.classList.toggle("active", button.dataset.preset === name));
  renderLabWeights();
}

function renderLabWeights() { // Render lab weights.
  const container = $("lab-weights");
  if (!container) return;
  const tickers = selectedTickers();
  container.innerHTML = "";
  tickers.forEach((ticker) => {
    const label = document.createElement("label");
    label.innerHTML = `<span>${escapeHtml(ticker)}</span>`;
    const input = document.createElement("input");
    input.type = "number";
    input.min = "0";
    input.max = "100";
    input.step = "1";
    input.value = Number(state.labWeights[ticker] || 0).toFixed(1);
    input.addEventListener("input", () => {
      state.labWeights[ticker] = Math.max(0, Number(input.value) || 0);
      updateLabWeightTotal();
    });
    const unit = document.createElement("small");
    unit.textContent = "%";
    label.append(input, unit);
    container.appendChild(label);
  });
  updateLabWeightTotal();
}

function updateLabWeightTotal() { // Update lab weight total.
  const total = Object.values(state.labWeights).reduce((sum, value) => sum + (Number(value) || 0), 0);
  $("lab-weight-total").textContent = `${total.toFixed(1)}%`;
  $("lab-weight-total").style.color = total > 0 ? "var(--accent)" : "var(--danger)";
  $("portfolio-compare-btn").disabled = total <= 0;
}

function initializeResearchLab() { // Initialize research lab.
  if (!$("lab-weights")) return;
  const tickers = selectedTickers();
  const sameUniverse = tickers.length && tickers.every((ticker) => Object.hasOwn(state.labWeights, ticker));
  if (!sameUniverse) setLabPreset("balanced");
  else renderLabWeights();
}

function pairedSummaryRows(portfolioA, portfolioB) { // Handle paired summary rows.
  return [
    ["Median terminal wealth", "p50", true],
    ["Annualized return", "annualized_return", true],
    ["Annualized volatility", "annualized_volatility", false],
    ["Sharpe ratio", "sharpe_ratio", true],
    ["Probability of loss", "probability_of_loss", false],
    ["Target success", "goal_success_probability", true],
    ["Expected target shortfall", "expected_goal_shortfall", false],
    ["Risk of ruin", "risk_of_ruin", false],
    ["Omega ratio", "omega_ratio", true],
    ["P95 time underwater", "max_underwater_months_p95", false],
    ["Worst max drawdown", "max_drawdown_worst", false],
  ].map(([label, key, higherIsBetter]) => [label, portfolioA.summary[key], portfolioB.summary[key], portfolioB.summary[key] - portfolioA.summary[key], key, higherIsBetter]);
}

function renderPairedComparison(portfolioB) { // Render paired comparison.
  const portfolioA = state.results;
  const count = Math.min(portfolioA.terminal.length, portfolioB.terminal.length);
  const differences = portfolioB.terminal.slice(0, count).map((value, index) => value - portfolioA.terminal[index]);
  const winRate = differences.filter((value) => value > 0).length / Math.max(count, 1);
  const totalPaths = Math.min(
    Number(portfolioA.reporting_sample?.total_paths || count),
    Number(portfolioB.reporting_sample?.total_paths || count),
  );
  const sampleNote = count < totalPaths
    ? ` · deterministic sample ${count.toLocaleString()} of ${totalPaths.toLocaleString()}`
    : "";
  $("paired-win-rate").textContent = `Portfolio B wins ${pct(winRate, 1)} of paired paths${sampleNote}`;
  const meanDifference = differences.reduce((sum, value) => sum + value, 0) / Math.max(count, 1);
  const variance = differences.reduce((sum, value) => sum + (value - meanDifference) ** 2, 0) / Math.max(count - 1, 1);
  const margin = 1.96 * Math.sqrt(variance / Math.max(count, 1));
  const conditionalLosses = differences.filter((value) => value < 0).map((value) => -value);
  const conditionalRegret = conditionalLosses.reduce((sum, value) => sum + value, 0) / Math.max(conditionalLosses.length, 1);
  const sortedA = [...portfolioA.terminal].sort((a, b) => a - b);
  const sortedB = [...portfolioB.terminal].sort((a, b) => a - b);
  const quantileChecks = Array.from({ length: 101 }, (_, index) => {
    const probability = index / 100;
    return quantileFromSorted(sortedB, probability) >= quantileFromSorted(sortedA, probability);
  });
  const dominanceShare = quantileChecks.filter(Boolean).length / quantileChecks.length;
  const evidence = [
    ["Mean paired difference", formatMetricValue("p50", meanDifference, portfolioA.currency)],
    ["95% Monte Carlo CI", `${formatMetricValue("p50", meanDifference - margin, portfolioA.currency)} to ${formatMetricValue("p50", meanDifference + margin, portfolioA.currency)}`],
    ["Median paired difference", formatMetricValue("p50", sampleQuantile(differences, 0.5), portfolioA.currency)],
    ["B higher by quantile", pct(dominanceShare, 0)],
    ["Conditional regret", formatMetricValue("p50", conditionalRegret, portfolioA.currency)],
  ];
  $("paired-evidence").innerHTML = evidence.map(([label, value]) =>
    `<div class="uncertainty-item"><span>${escapeHtml(label)}</span><strong>${escapeHtml(value)}</strong></div>`
  ).join("");
  const rows = pairedSummaryRows(portfolioA, portfolioB).map(([label, a, b, difference, key, higherIsBetter]) => {
    const percentKey = PERCENT_METRICS.has(key);
    const formatter = percentKey ? (value) => pct(value, 2) : (value) => formatMetricValue(key, value, portfolioA.currency);
    const differenceText = `${difference >= 0 ? "+" : ""}${formatter(difference)}`;
    const favorable = higherIsBetter ? difference >= 0 : difference <= 0;
    return `<tr><td>${escapeHtml(label)}</td><td>${escapeHtml(formatter(a))}</td><td>${escapeHtml(formatter(b))}</td><td class="${favorable ? "difference-positive" : "difference-negative"}">${escapeHtml(differenceText)}</td></tr>`;
  });
  $("paired-summary").innerHTML = `<table><thead><tr><th>Metric</th><th>Portfolio A</th><th>Portfolio B</th><th>B − A</th></tr></thead><tbody>${rows.join("")}</tbody></table>`;
  histChart($("chart-paired-difference"), differences, 45, "Terminal wealth difference", "#a8b79b");
  lineChart($("chart-paired-wealth"), portfolioA.wealth.periods, [
    { name: "A P05", color: "#78909c", values: portfolioA.wealth.p05 },
    { name: "A median", color: "#b8d0d6", values: portfolioA.wealth.median },
    { name: "A P95", color: "#d7e4e7", values: portfolioA.wealth.p95 },
    { name: "B P05", color: "#a56f3f", values: portfolioB.wealth.p05 },
    { name: "B median", color: "#d7a86e", values: portfolioB.wealth.median },
    { name: "B P95", color: "#f0cf9f", values: portfolioB.wealth.p95 },
  ]);
  const percentileLabels = Array.from({ length: 51 }, (_, index) => index * 2);
  lineChart(
    $("chart-paired-quantiles"),
    percentileLabels,
    [
      { name: "Portfolio A", color: "#b8d0d6", values: percentileLabels.map((value) => quantileFromSorted(sortedA, value / 100)) },
      { name: "Portfolio B", color: "#d7a86e", values: percentileLabels.map((value) => quantileFromSorted(sortedB, value / 100)) },
    ],
    {
      numericX: true,
      xLabel: "Terminal percentile",
      yLabel: "Terminal wealth",
      xFormatter: (value) => `${value}%`,
      yFormatter: (value) => compactCurrency(value, portfolioA.currency),
      valueFormatter: (value) => formatMetricValue("p50", value, portfolioA.currency),
      tooltipTitle: (value) => `${value}th percentile`,
    },
  );
  $("paired-results").classList.remove("hidden");
  state.pairedResults = portfolioB;
}

async function onPortfolioCompare() { // Handle portfolio compare.
  if (!state.results || !state.lastSimPayload) return;
  const button = $("portfolio-compare-btn");
  const status = $("portfolio-compare-status");
  button.disabled = true;
  showOverlay("Running paired portfolio...", "Reusing the same seed and market-path assumptions");
  try {
    const payload = { ...state.lastSimPayload, weights: { ...state.labWeights }, walk_forward: false };
    const data = await postJSON("/api/simulate", payload, jobContext("comparison"));
    renderPairedComparison(data);
    setStatus(status, "Paired comparison complete. Both portfolios used identical seeded market paths.");
    notify("Paired comparison complete", "success");
  } catch (error) {
    setStatus(status, error.message, true);
    notify(error.message, "error");
  } finally {
    hideOverlay();
    updateLabWeightTotal();
  }
}

function renderRebalancingSensitivity(results, currency) {
  $("rebalance-sensitivity-table").innerHTML = "<table><thead><tr><th>Schedule</th><th>Median wealth</th><th>Return</th><th>Volatility</th><th>Mean drawdown</th><th>Sharpe</th></tr></thead><tbody>" +
    results.map((row) => `<tr><td><strong>${escapeHtml(row[0])}</strong></td><td>${formatMetricValue("p50", row[1], currency)}</td><td>${pct(row[2])}</td><td>${pct(row[3])}</td><td>${pct(row[4])}</td><td>${fmt(row[5], 2)}</td></tr>`).join("") + "</tbody></table>";
}

async function onRebalancingSensitivity() { // Handle rebalancing sensitivity.
  if (!state.lastSimPayload) return;
  const button = $("rebalance-sensitivity-btn");
  const status = $("rebalance-status");
  button.disabled = true;
  showOverlay("Analyzing rebalancing...", "Preparing four paired schedules");
  try {
    const data = await postJSON("/api/rebalance", state.lastSimPayload, jobContext("rebalance"));
    renderRebalancingSensitivity(data.rows, data.currency);
    setStatus(status, "Sensitivity sweep complete using identical seeds and up to 1,000 paths per schedule.");
  } catch (error) {
    setStatus(status, error.message, true);
  } finally {
    hideOverlay();
    button.disabled = false;
  }
}

function scenarioLibrary() { // Handle scenario library.
  try { return JSON.parse(localStorage.getItem("mcq-scenario-library") || "[]"); }
  catch (error) { return []; }
}

function captureScenarioSnapshot() { // Handle capture scenario snapshot.
  saveControls();
  const controls = JSON.parse(localStorage.getItem("mcq-controls") || "{}");
  controls.csvEnabled = false;
  controls.selected = selectedTickers();
  controls.weights = gatherWeights();
  controls.savedAt = new Date().toISOString();
  return controls;
}

function refreshScenarioLibrary() { // Handle refresh scenario library.
  const select = $("saved-scenario-select");
  const selected = select.value;
  select.innerHTML = '<option value="">Choose a saved scenario</option>';
  scenarioLibrary().forEach((entry) => {
    const option = document.createElement("option");
    option.value = entry.id;
    option.textContent = entry.name;
    select.appendChild(option);
  });
  select.value = selected;
}

function saveScenarioToLibrary() { // Handle save scenario to library.
  const name = $("scenario-name").value.trim() || `Scenario ${new Date().toLocaleDateString()}`;
  const library = scenarioLibrary();
  library.unshift({ id: String(Date.now()), name, data: captureScenarioSnapshot() });
  localStorage.setItem("mcq-scenario-library", JSON.stringify(library.slice(0, 20)));
  refreshScenarioLibrary();
  $("saved-scenario-select").value = library[0].id;
  notify(`Saved “${name}” locally`, "success");
}

function encodeScenario(data) { // Convert encode scenario.
  const bytes = new TextEncoder().encode(JSON.stringify(data));
  let binary = "";
  bytes.forEach((byte) => { binary += String.fromCharCode(byte); });
  return btoa(binary).replaceAll("+", "-").replaceAll("/", "_").replace(/=+$/, "");
}

function decodeScenario(encoded) { // Convert decode scenario.
  const normalized = encoded.replaceAll("-", "+").replaceAll("_", "/");
  const binary = atob(normalized.padEnd(Math.ceil(normalized.length / 4) * 4, "="));
  return JSON.parse(new TextDecoder().decode(Uint8Array.from(binary, (character) => character.charCodeAt(0))));
}

function applyScenarioSnapshot(data, reload = true) { // Handle apply scenario snapshot.
  applyControlSnapshot(data);
  $("csv-enabled").checked = false;
  renderDecumulationEditor();
  renderTickerComposer();
  syncDataSourceUI();
  updateMethodologyControls();
  saveControls();
  if (reload) onLoad();
}

async function shareScenario() { // Handle share scenario.
  const encoded = encodeScenario(captureScenarioSnapshot());
  const url = `${location.href.split("?")[0]}?scenario=${encoded}`;
  try {
    await navigator.clipboard.writeText(url);
    notify("Reproducible scenario link copied", "success");
  } catch (error) {
    window.prompt("Copy this reproducible scenario link:", url);
  }
}

function loadSavedScenario() { // Load saved scenario.
  const id = $("saved-scenario-select").value;
  const entry = scenarioLibrary().find((item) => item.id === id);
  if (!entry) return notify("Choose a saved scenario first.", "error");
  applyScenarioSnapshot(entry.data);
  notify(`Loaded “${entry.name}”`, "success");
}

function deleteSavedScenario() { // Handle delete saved scenario.
  const id = $("saved-scenario-select").value;
  if (!id) return;
  localStorage.setItem("mcq-scenario-library", JSON.stringify(scenarioLibrary().filter((item) => item.id !== id)));
  refreshScenarioLibrary();
  notify("Saved scenario deleted", "success");
}

function restoreScenarioFromUrl() { // Handle restore scenario from url.
  const encoded = new URLSearchParams(location.search).get("scenario");
  if (!encoded) return;
  try {
    applyScenarioSnapshot(decodeScenario(encoded), false);
    notify("Shared scenario loaded", "success");
  } catch (error) {
    notify("The shared scenario link is invalid.", "error");
  }
}

/* ---------- Init ---------- */

function init() { // Initialize init.
  const today = new Date().toISOString().slice(0, 10);
  $("yahoo-end").value = today;

  SYNTHETIC_OPTIONS.forEach((ticker) => {
    const label = document.createElement("label");
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.value = ticker;
    label.appendChild(checkbox);
    label.appendChild(document.createTextNode(ticker));
    $("synthetic-options").appendChild(label);
  });

  const startSelect = $("start-state");
  REGIME_ORDER.forEach((state) => {
    const option = document.createElement("option");
    option.value = REGIME_NAMES[state];
    option.textContent = REGIME_NAMES[state];
    startSelect.appendChild(option);
  });

  const transition = $("transition-uncertainty");
  transition.addEventListener("input", () => { $("transition-uncertainty-output").textContent = Number(transition.value).toFixed(2); });
  const macroTransition = $("macro-transition-weight");
  macroTransition.addEventListener("input", () => { $("macro-transition-weight-output").textContent = Number(macroTransition.value).toFixed(2); });

  const sliderBox = $("corr-sliders");
  REGIME_ORDER.forEach((state) => {
    const label = document.createElement("label");
    const slider = document.createElement("input");
    slider.type = "range";
    slider.min = "-1";
    slider.max = "1";
    slider.step = "0.05";
    slider.value = DEFAULT_CORRELATIONS[state];
    slider.dataset.state = state;
    const output = document.createElement("output");
    const update = () => { output.textContent = Number(slider.value).toFixed(2); }; // Update the slider value label.
    slider.addEventListener("input", update);
    update();
    label.appendChild(document.createTextNode(REGIME_NAMES[state]));
    label.appendChild(slider);
    label.appendChild(output);
    sliderBox.appendChild(label);
  });

  function syncCsvEnabled() { // Update the interface for sync csv enabled.
    const hasFiles = $("csv-prices").files.length > 0 || $("csv-macro").files.length > 0;
    if (hasFiles) $("csv-enabled").checked = true;
    syncDataSourceUI();
    toggleSourceGroups();
  }

  $("csv-enabled").addEventListener("change", () => {
    syncDataSourceUI();
    toggleSourceGroups();
  });
  $("csv-prices").addEventListener("change", syncCsvEnabled);
  $("csv-macro").addEventListener("change", syncCsvEnabled);

  const resultTabs = [...document.querySelectorAll(".tab-btn")];
  resultTabs.forEach((btn, index) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    btn.addEventListener("keydown", (event) => {
      const offsets = { ArrowRight: 1, ArrowLeft: -1 };
      let next;
      if (event.key in offsets) next = (index + offsets[event.key] + resultTabs.length) % resultTabs.length;
      else if (event.key === "Home") next = 0;
      else if (event.key === "End") next = resultTabs.length - 1;
      else return;
      event.preventDefault();
      switchTab(resultTabs[next].dataset.tab);
      resultTabs[next].focus({ preventScroll: true });
      resultTabs[next].scrollIntoView({ block: "nearest", inline: "nearest" });
    });
  });

  $("run-btn").addEventListener("click", onRun);
  $("safe-rate-btn").addEventListener("click", onSafeRate);
  $("download-summary").addEventListener("click", onDownloadSummary);
  $("download-diagnostics").addEventListener("click", onDownloadDiagnostics);
  $("download-wealth").addEventListener("click", onDownloadWealth);
  $("download-json").addEventListener("click", onDownloadJson);
  $("preset-select").addEventListener("change", applyPreset);
  $("theme-toggle").addEventListener("click", toggleTheme);
  $("equalize-btn").addEventListener("click", equalizeWeights);
  $("reset-btn").addEventListener("click", resetControls);
  $("edit-scenario").addEventListener("click", editScenario);
  $("portfolio-compare-btn").addEventListener("click", onPortfolioCompare);
  $("rebalance-sensitivity-btn").addEventListener("click", onRebalancingSensitivity);
  document.querySelectorAll(".lab-preset").forEach((button) => button.addEventListener("click", () => setLabPreset(button.dataset.preset)));
  $("save-scenario-btn").addEventListener("click", saveScenarioToLibrary);
  $("share-scenario-btn").addEventListener("click", shareScenario);
  $("load-scenario-btn").addEventListener("click", loadSavedScenario);
  $("delete-scenario-btn").addEventListener("click", deleteSavedScenario);
  $("add-decumulation-phase").addEventListener("click", () => {
    syncDecumulationFromRows();
    const next = defaultDecumulationPhase();
    const previous = state.decumulation.phases.at(-1);
    if (previous) {
      if (previous.end_month >= Number($("periods").value)) {
        notify("Shorten the current last phase before adding another one.", "error");
        return;
      }
      next.start_month = Math.min(Number($("periods").value), previous.end_month + 1);
      next.end_month = Number($("periods").value);
    }
    state.decumulation.phases.push(next);
    renderDecumulationEditor();
    saveControls();
  });
  $("add-decumulation-event").addEventListener("click", () => {
    syncDecumulationFromRows();
    state.decumulation.events.push({ month: 1, real_amount: Math.max(Number($("initial-value").value) * 0.1, 1) });
    renderDecumulationEditor();
    saveControls();
  });
  $("decumulation-mode").addEventListener("change", () => { syncDecumulationFromRows(); renderDecumulationEditor(); });
  $("periods").addEventListener("change", renderDecumulationEditor);

  document.addEventListener("input", () => { updateMethodologyControls(); saveControls(); });
  document.addEventListener("change", () => { updateMethodologyControls(); saveControls(); });
  document.addEventListener("keydown", (event) => {
    if ((event.metaKey || event.ctrlKey) && event.key === "Enter" && !$("run-btn").disabled) {
      event.preventDefault();
      onRun();
    }
  });

  window.addEventListener("analysis-job", handleJobProgress);
  $("job-cancel").addEventListener("click", async () => {
    $("job-cancel").disabled = true;
    try { await cancelJob(); }
    catch (error) { $("job-cancel").disabled = false; notify(error.message, "error"); }
  });
  $("job-detach").addEventListener("click", detachJob);
  $("job-reconnect").addEventListener("click", () => recoverAnalysis());
  $("job-retry").addEventListener("click", () => recoverAnalysis(true));
  $("job-dismiss").addEventListener("click", () => { forgetJob(); refreshJobRecovery(); });
  $("overlay").addEventListener("keydown", (event) => {
    if (event.key !== "Tab") return;
    const buttons = [...$("overlay").querySelectorAll("button:not(:disabled)")].filter((b) => b.offsetParent !== null);
    if (!buttons.length) { event.preventDefault(); return; }
    const index = buttons.indexOf(document.activeElement);
    event.preventDefault();
    buttons[(index + (event.shiftKey ? buttons.length - 1 : 1)) % buttons.length].focus();
  });
  restoreControls();
  refreshJobRecovery();
  renderDecumulationEditor();
  setupMarketDataExperience();
  restoreScenarioFromUrl();
  refreshScenarioLibrary();
  setupExperience();
  setupDynamicExperience();
  $("transition-uncertainty-output").textContent = Number($("transition-uncertainty").value).toFixed(2);
  $("macro-transition-weight-output").textContent = Number($("macro-transition-weight").value).toFixed(2);
  toggleSourceGroups();
  updateMethodologyControls();
  applyTheme(localStorage.getItem("mcq-theme") || "light");

  fetch("/api/health")
    .then((response) => response.json())
    .then(() => {
      const badge = $("connection");
      badge.textContent = "connected";
      badge.className = "badge badge-ok";
      if (savedJob() && !savedJob().delivered) {
        recoverAnalysis();
      } else if (savedJob()?.delivered) {
        setStatus($("load-message"), "Restore your saved results or load data for a new analysis.");
        updateRunAvailability();
      } else if (new URLSearchParams(window.location.search).has("skipAutoLoad")) {
        setStatus($("load-message"), "Connected. Choose custom files or run to load market data.");
        updateRunAvailability();
      } else {
        onLoad();
      }
    })
    .catch(() => {
      const badge = $("connection");
      badge.textContent = "backend offline";
      badge.className = "badge badge-error";
    });
}

document.addEventListener("DOMContentLoaded", init);
