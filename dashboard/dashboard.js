"use strict";

const byId = (id) => document.getElementById(id);
const integer = new Intl.NumberFormat("ru-RU");
const decimal = new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 2 });
const clock = new Intl.DateTimeFormat("ru-RU", { hour: "2-digit", minute: "2-digit", second: "2-digit" });
const preciseClock = new Intl.DateTimeFormat("ru-RU", {
  hour: "2-digit", minute: "2-digit", second: "2-digit", fractionalSecondDigits: 3,
});
const dateTime = new Intl.DateTimeFormat("ru-RU", {
  day: "2-digit", month: "2-digit", year: "numeric", hour: "2-digit", minute: "2-digit", second: "2-digit",
});
const sourceNames = { live: "Живой захват", replay: "Воспроизведение", offline: "Офлайн-анализ" };
const detectorNames = {
  core: "Основной блок", general: "Общая модель", telnet: "Telnet", ack: "TCP ACK",
  scan: "Горизонтальное сканирование", vertical_scan: "Вертикальное сканирование",
  upload: "Длительная загрузка", web_followup: "Контекст HTTP",
  windows_tcp_profile: "Профиль Windows TCP",
  ipv6_dns_repetition: "Повторы DNS по IPv6",
  botnet_service_context: "DNS, SMTP и HTTP на фоне рассылки и сканирования",
  ipv4_dns_failure_burst: "Серия отрицательных ответов DNS по IPv4",
  mqtt: "MQTT", mqtt_novelty: "Аномалия MQTT", mqtt_upload: "Загрузка MQTT",
  modbus: "Modbus", modbus_client_policy: "Политика Modbus",
};
const protocols = { 0: "Прочие", 1: "ICMP", 6: "TCP", 17: "UDP", 58: "ICMPv6" };
const pageSize = 20;

const state = {
  pinnedRun: new URLSearchParams(location.search).get("run") || "",
  currentRun: null, page: 1, pages: 1, request: null, filterTimer: null,
};
let chartPoints = [];
let chartGeometry = null;
let lastChart = "";
let lastAlertView = "";
let lastAlertRows = "";

function show(id, text) {
  const element = byId(id);
  if (element.textContent !== text) element.textContent = text;
}

function formatNumber(value) {
  return value == null ? "—" : integer.format(value);
}

function formatSeconds(value) {
  return value == null ? "—" : `${decimal.format(value)} с`;
}

function formatTime(value, formatter = dateTime) {
  if (!value) return "—";
  const stamp = new Date(value);
  return Number.isNaN(stamp.getTime()) ? "—" : formatter.format(stamp);
}

function formatEndpoint(address, port) {
  if (!address) return "—";
  if (port == null) return address;
  return address.includes(":") ? `[${address}]:${port}` : `${address}:${port}`;
}

function renderStatusbar(run = {}, summary = {}) {
  show("footer-source", sourceNames[run.source] || "Нет данных");
  show("footer-packets", formatNumber(summary.packets));
  show("footer-flows", formatNumber(summary.flows));
  byId("footer-interface-item").hidden = !summary.interface;
  show("footer-interface", String(summary.interface ?? ""));
  byId("footer-queue-item").hidden = summary.max_queue_seconds == null;
  show("footer-queue", formatSeconds(summary.max_queue_seconds));
}

function setOptions(select, items, selected) {
  const previous = Array.from(select.options, (option) => [option.value, option.textContent]);
  if (JSON.stringify(previous) !== JSON.stringify(items)) {
    select.replaceChildren(...items.map(([value, name]) => new Option(name, value)));
  }
  if (select.value !== selected) select.value = selected;
}

async function getJSON(url, signal) {
  const response = await fetch(url, { signal, cache: "no-store" });
  if (!response.ok) throw new Error(`Панель не получила данные прогона (HTTP ${response.status}).`);
  return response.json();
}

async function refresh(force = false) {
  if (state.request && !force) return;
  if (!byId("port").checkValidity()) return;
  state.request?.abort();
  const request = new AbortController();
  state.request = request;
  try {
    const { runs } = await getJSON("/api/runs", request.signal);
    if (request.signal.aborted) return;
    if (!runs.some((run) => run.id === state.pinnedRun)) state.pinnedRun = "";
    setOptions(byId("run-select"), [["", "Последний прогон"], ...runs.map((run) => [
      run.id, `${sourceNames[run.source]} · ${run.label}`,
    ])], state.pinnedRun);
    const selected = runs.find((run) => run.id === state.pinnedRun) || runs[0];
    if (!selected) {
      state.currentRun = null;
      byId("run-content").hidden = true;
      byId("no-runs").hidden = false;
      byId("connection-error").hidden = true;
      show("run-description", "");
      renderStatusbar();
      return;
    }

    if (state.currentRun !== selected.id) {
      state.currentRun = selected.id;
      state.page = 1;
      byId("detector").value = "";
    }
    const query = new URLSearchParams({
      address: byId("address").value.trim(), detector: byId("detector").value,
      page: state.page, page_size: pageSize,
    });
    if (byId("port").value) query.set("port", byId("port").value);
    const view = `/api/runs/${selected.id}?${query}`;
    const snapshot = await getJSON(view, request.signal);
    if (request.signal.aborted) return;
    byId("connection-error").hidden = true;
    byId("no-runs").hidden = true;
    byId("run-content").hidden = false;
    render(snapshot, view);
  } catch (error) {
    if (request.signal.aborted) return;
    show("connection-error", error instanceof TypeError ?
      "Связь с панелью прервана. Проверьте запуск сервера." : error.message);
    byId("connection-error").hidden = false;
    byId("no-runs").hidden = true;
  } finally {
    if (state.request === request) {
      state.request = null;
      byId("loading").hidden = true;
    }
  }
}

function render({ run, summary, activity, alerts }, view) {
  show("run-description", `${sourceNames[run.source]} · ${run.label}`);
  byId("run-error").hidden = !summary.error;
  show("run-error", summary.error || "");
  show("packets", formatNumber(summary.packets));
  show("packets-detail", `Потери при захвате ${formatNumber(summary.packets_dropped)}`);
  show("flows", formatNumber(summary.flows));
  show("flows-detail", `Оценено ${formatNumber(summary.classified)} · Пропущено ${formatNumber(summary.skipped)}`);
  show("alert-count", formatNumber(summary.alerts));
  byId("alert-count").closest(".metric").classList.toggle("active", summary.alerts > 0);
  show("alert-detail", alerts.detectors.length ? `Детекторов ${formatNumber(alerts.detectors.length)}` : "");
  show("delay", formatSeconds(summary.max_delay_ms == null ? null : summary.max_delay_ms / 1000));
  const delayBasis = {
    last_packet: "От последнего пакета до решения",
    scheduled_fragment_ready: "От готовности фрагмента до решения",
  };
  show("delay-detail", delayBasis[summary.delay_basis] || "Нет замера задержки");
  show("fragments", formatNumber(summary.fragments));
  show("queue-time", formatSeconds(summary.max_queue_seconds));
  show("processing-time", formatSeconds(summary.max_processing_seconds));
  show("discarded", formatNumber(summary.packets_discarded));
  show("elapsed", formatSeconds(summary.elapsed_seconds));
  renderStatusbar(run, summary);
  renderActivity(activity);
  renderAlerts(alerts, view);
}

function cell(row, value, className) {
  const element = row.insertCell();
  element.textContent = value;
  if (className) element.className = className;
  return element;
}

function renderAlerts(alerts, view) {
  const detector = byId("detector");
  const detectorValue = detector.value;
  setOptions(detector, [["", "Все детекторы"], ...alerts.detectors.map((name) => [name, detectorNames[name] || name])],
             alerts.detectors.includes(detectorValue) ? detectorValue : "");
  show("journal-count", alerts.matched === alerts.total ? `Всего ${formatNumber(alerts.total)}` :
       `Найдено ${formatNumber(alerts.matched)} из ${formatNumber(alerts.total)}`);
  const rowKey = JSON.stringify(alerts.rows);
  if (rowKey !== lastAlertRows) {
    drawAlertRows(alerts.rows);
    lastAlertRows = rowKey;
  }
  if (view !== lastAlertView) {
    byId("alert-table-wrap").scrollTop = 0;
    lastAlertView = view;
  }
  byId("alert-empty").hidden = Boolean(alerts.rows.length);
  show("alert-empty", alerts.total ? "По этим фильтрам тревог нет." : "В журнале пока нет тревог");
  state.page = alerts.page;
  state.pages = alerts.pages;
  const first = (state.page - 1) * pageSize + 1;
  show("page-info", alerts.matched ? `${formatNumber(first)}–${formatNumber(first - 1 + alerts.rows.length)} из ${formatNumber(alerts.matched)}` : "");
  byId("prev-page").disabled = state.page <= 1;
  byId("next-page").disabled = state.page >= state.pages;
}

function drawAlertRows(rows) {
  const body = document.createDocumentFragment();
  for (const alert of rows) {
    const row = document.createElement("tr");
    const time = cell(row, formatTime(alert.decision_utc || alert.started_utc), "date-cell");
    time.title = alert.decision_utc ? "Время решения IDS" : "Начало потока";
    cell(row, formatEndpoint(alert.src_ip, alert.src_port), "endpoint");
    cell(row, formatEndpoint(alert.dst_ip, alert.dst_port), "endpoint");
    cell(row, protocols[alert.protocol] ?? formatNumber(alert.protocol), "protocol-cell");
    const tags = document.createElement("div");
    tags.className = "detector-tags";
    for (const name of alert.detectors) {
      const tag = document.createElement("span");
      tag.className = "detector-tag";
      tag.textContent = detectorNames[name] || name;
      tag.title = name;
      tags.append(tag);
    }
    cell(row, "").append(tags);
    cell(row, formatSeconds(alert.delay_ms == null ? null : alert.delay_ms / 1000), "duration-cell");
    body.append(row);
  }
  byId("alert-rows").replaceChildren(body);
}

function renderActivity({ axis, points, total }) {
  byId("chart-empty").hidden = Boolean(points.length);
  byId("legend-classified").hidden = !points.some((point) => point.classified != null);
  const caption = axis === "fragments" ? "Завершённые фрагменты · время записи" : "Тревоги по минутам";
  show("activity-description", total > points.length ? `${caption} · последние ${points.length} из ${total}` : caption);
  byId("activity-chart").setAttribute("aria-label", points.map((point) =>
    `${point.label}, оценено ${formatNumber(point.classified)}, тревог ${formatNumber(point.alerts)}`).join("; ") || "Для графика пока нет данных");
  const chartKey = JSON.stringify(points);
  if (chartKey !== lastChart) {
    chartPoints = points;
    lastChart = chartKey;
    drawChart();
  }
}

function drawChart() {
  const canvas = byId("activity-chart");
  const { width, height } = canvas.getBoundingClientRect();
  if (width < 80 || height < 60) return;
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  chartGeometry = null;
  byId("chart-tooltip").hidden = true;
  if (!chartPoints.length) return;

  const style = getComputedStyle(canvas);
  const color = (name) => style.getPropertyValue(name).trim();
  const max = Math.max(1, ...chartPoints.flatMap((point) => [point.classified || 0, point.alerts || 0]));
  const magnitude = 10 ** Math.floor(Math.log10(Math.max(1, max / 4)));
  const step = Math.max(1, Math.ceil(max / (4 * magnitude)) * magnitude);
  const scaleMax = Math.ceil(max / step) * step;
  ctx.font = `11px ${color("--mono")}`;
  const left = Math.ceil(ctx.measureText(formatNumber(scaleMax)).width) + 17;
  const right = width - 13;
  const top = 13;
  const bottom = height - 27;
  const scale = (bottom - top) / scaleMax;
  const slot = (right - left) / chartPoints.length;
  const drawClassified = chartPoints.some((point) => point.classified != null);
  const bar = Math.max(1, Math.min(20, slot * (drawClassified ? .25 : .42)));
  const gap = Math.min(4, slot * .12);
  const labelStep = Math.max(1, Math.ceil(chartPoints.length / Math.max(1, Math.floor((right - left) / 98))));
  const stamps = chartPoints.map((point) => point.time_utc && formatTime(point.time_utc, clock));

  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillStyle = color("--quiet");
  ctx.strokeStyle = color("--chart-grid");
  ctx.beginPath();
  for (let tick = 0; tick <= scaleMax; tick += step) {
    const y = bottom - tick * scale;
    ctx.moveTo(left, Math.floor(y) + .5);
    ctx.lineTo(right, Math.floor(y) + .5);
    ctx.fillText(formatNumber(tick), left - 8, y);
  }
  ctx.stroke();

  ctx.beginPath();
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (let index = 0; index < chartPoints.length; index += labelStep) {
    const point = chartPoints[index];
    const center = left + slot * (index + .5);
    const x = Math.floor(center) + .5;
    const repeated = stamps[index] && (stamps[index] === stamps[index - 1] || stamps[index] === stamps[index + 1]);
    const label = point.time_utc ? formatTime(point.time_utc, repeated ? preciseClock : clock) :
      point.label === "Конец сеанса" ? "Конец" : point.label;
    ctx.moveTo(x, top);
    ctx.lineTo(x, bottom);
    ctx.fillText(label, center, bottom + 7, Math.min(98, slot * labelStep - 2));
  }
  ctx.setLineDash([2, 4]);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.strokeStyle = color("--chart-axis");
  ctx.beginPath();
  ctx.moveTo(left - .5, top);
  ctx.lineTo(left - .5, bottom + .5);
  ctx.lineTo(right, bottom + .5);
  ctx.stroke();

  const classifiedColor = color("--blue");
  const alertColor = color("--alert");
  chartPoints.forEach((point, index) => {
    const center = left + slot * (index + .5);
    if (point.classified) {
      ctx.fillStyle = classifiedColor;
      ctx.fillRect(center - bar - gap / 2, bottom - point.classified * scale, bar, point.classified * scale);
    }
    if (point.alerts) {
      ctx.fillStyle = alertColor;
      ctx.fillRect(drawClassified ? center + gap / 2 : center - bar / 2, bottom - point.alerts * scale,
                   bar, point.alerts * scale);
    }
  });
  chartGeometry = { left, right, slot };
}

byId("activity-chart").addEventListener("pointermove", (event) => {
  const tooltip = byId("chart-tooltip");
  if (!chartGeometry || event.offsetX < chartGeometry.left || event.offsetX >= chartGeometry.right) {
    tooltip.hidden = true;
    return;
  }
  const point = chartPoints[Math.floor((event.offsetX - chartGeometry.left) / chartGeometry.slot)];
  const stamp = point.time_utc ? ` · ${formatTime(point.time_utc, preciseClock)}` : "";
  const classified = point.classified == null ? "" : `\nОценено ${formatNumber(point.classified)}`;
  tooltip.textContent = `${point.label}${stamp}${classified}\nТревоги ${formatNumber(point.alerts)}`;
  tooltip.hidden = false;
  const area = byId("chart-area");
  tooltip.style.left = `${Math.max(8, Math.min(area.clientWidth - tooltip.offsetWidth - 8, event.offsetX + 20))}px`;
  tooltip.style.top = `${Math.max(4, event.offsetY - tooltip.offsetHeight - 8)}px`;
});
byId("activity-chart").addEventListener("pointerleave", () => { byId("chart-tooltip").hidden = true; });
new ResizeObserver(drawChart).observe(byId("chart-area"));

byId("run-select").addEventListener("change", (event) => {
  state.pinnedRun = event.target.value;
  const url = new URL(location.href);
  if (state.pinnedRun) url.searchParams.set("run", state.pinnedRun);
  else url.searchParams.delete("run");
  history.replaceState(null, "", url);
  refresh(true);
});
byId("refresh").addEventListener("click", () => refresh(true));
byId("auto-refresh").addEventListener("change", (event) => { if (event.target.checked) refresh(true); });

function filterChanged() {
  clearTimeout(state.filterTimer);
  state.page = 1;
  state.filterTimer = setTimeout(() => refresh(true), 180);
}

byId("filters").addEventListener("input", filterChanged);
byId("filters").addEventListener("reset", filterChanged);
byId("filters").addEventListener("submit", (event) => { event.preventDefault(); filterChanged(); });
byId("prev-page").addEventListener("click", () => { if (state.page > 1) { state.page--; refresh(true); } });
byId("next-page").addEventListener("click", () => { if (state.page < state.pages) { state.page++; refresh(true); } });
setInterval(() => { if (byId("auto-refresh").checked && !document.hidden) refresh(); }, 2000);
refresh();
