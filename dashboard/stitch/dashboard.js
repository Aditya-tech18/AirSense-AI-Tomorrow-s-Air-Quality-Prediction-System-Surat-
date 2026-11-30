async function getData(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`API error: ${path}`);
  return response.json();
}

const fmt = n => Number(n).toFixed(1);
const dateFmt = d => new Date(d + "T00:00:00").toLocaleDateString(
  "en-IN", { day: "2-digit", month: "short", year: "numeric" }
);

function addPanel(parent, id, title, content) {
  let panel = document.getElementById(id);
  if (!panel) {
    panel = document.createElement("div");
    panel.id = id;
    panel.className =
      "rounded-xl bg-surface-container-low border border-outline-variant/40 p-5 mt-4";
    parent.prepend(panel);
  }
  panel.innerHTML = `<h3 class="font-headline text-title-lg mb-3">${title}</h3>${content}`;
  return panel;
}

async function renderHome() {
  const d = await getData("/dashboard-data/home");

  const card = document.getElementById("card-prediction-hero");
  if (card) {
    addPanel(card, "real-forecast-data", "Tomorrow's PM2.5 Prediction",
      `<div class="text-4xl font-bold tabular-nums">${fmt(d.predicted_next_day_pm25)} <span class="text-base">µg/m³</span></div>
       <p class="mt-2 text-sm">Target date: ${dateFmt(d.forecast_target_date)}</p>
       <p class="text-sm">Latest observation: ${dateFmt(d.latest_observation_date)} · ${fmt(d.latest_pm25_today)} µg/m³</p>
       <p class="text-xs mt-2 opacity-70">Model prediction · ${d.model} · Historical dataset, not live sensor data</p>`);
  }

  const svg = document.getElementById("home-trend-svg");
  if (svg && d.trend_7_days?.length) {
    const points = d.trend_7_days;
    const forecast = Number(d.predicted_next_day_pm25);
    const values = [...points.map(p => Number(p.actual)), forecast];
    const max = Math.max(...values) * 1.15;
    const min = 0;
    const x = i => 75 + i * (820 / (values.length - 1));
    const y = v => 245 - ((v - min) / (max - min)) * 205;
    const coords = values.map((v, i) => `${x(i)},${y(v)}`).join(" ");

    const oldLine = svg.querySelector("#home-real-line");
    if (oldLine) oldLine.remove();
    const oldArea = svg.querySelector("#home-real-area");
    if (oldArea) oldArea.remove();

    const ns = "http://www.w3.org/2000/svg";
    const line = document.createElementNS(ns, "polyline");
    line.id = "home-real-line";
    line.setAttribute("points", coords);
    line.setAttribute("fill", "none");
    line.setAttribute("stroke", "#0055FF");
    line.setAttribute("stroke-width", "3");
    line.setAttribute("stroke-linejoin", "round");
    svg.appendChild(line);

    const group = document.getElementById("chart-points");
    if (group) {
      group.innerHTML = "";
      values.forEach((v, i) => {
        const c = document.createElementNS(ns, "circle");
        c.setAttribute("cx", x(i));
        c.setAttribute("cy", y(v));
        c.setAttribute("r", i === values.length - 1 ? "7" : "5");
        c.setAttribute("fill", i === values.length - 1 ? "#0095F8" : "#FFFFFF");
        c.setAttribute("stroke", "#0055FF");
        c.setAttribute("stroke-width", "3");
        c.setAttribute("data-date", i === values.length - 1
          ? dateFmt(d.forecast_target_date) : dateFmt(points[i].date));
        c.setAttribute("data-val", `${fmt(v)} µg/m³`);
        c.setAttribute("data-kind", i === values.length - 1
          ? "AI Prediction" : "Actual • Historical Dataset");
        group.appendChild(c);
      });
    }
  }

  const badge = document.getElementById("badge-historical");
  if (badge) badge.textContent = `Dataset through ${dateFmt(d.latest_observation_date)}`;
}

async function renderCity() {
  const d = await getData("/dashboard-data/city-insights");
  const stats = d.zone_statistics;
  const central = stats.find(z => z.station_zone === "Central");
  const name = document.getElementById("inspector-zone-name");
  if (name && central) name.textContent = "Central Zone";

  for (const [id, value] of [
    ["inspector-avg", central ? `${fmt(central.mean)} µg/m³` : "N/A"],
    ["inspector-count", central ? `${central.count} records` : "N/A"],
    ["inspector-max", central ? `${fmt(central.max)} µg/m³` : "N/A"],
    ["inspector-min", central ? `${fmt(central.min)} µg/m³` : "N/A"]
  ]) {
    const el = document.getElementById(id);
    if (el) el.textContent = value;
  }

  const trend = document.getElementById("inspector-trend");
  if (trend) trend.textContent =
    `Historical daily mean: ${fmt(d.last_7_days_mean)} µg/m³ (latest 7 available dates) vs ${fmt(d.previous_7_days_mean)} µg/m³ (previous 7).`;

  const section = document.getElementById("inspector-zone-name")?.parentElement;
  if (section) {
    addPanel(section, "real-zone-statistics", "Actual Zone Statistics",
      `<div class="grid grid-cols-1 sm:grid-cols-3 gap-3">${
        stats.map(z => `<div class="rounded-lg p-3 bg-surface-container">
          <div class="font-semibold">${z.station_zone}</div>
          <div class="text-xl font-bold">${fmt(z.mean)} µg/m³</div>
          <div class="text-xs opacity-70">Min ${fmt(z.min)} · Max ${fmt(z.max)}</div>
          <div class="text-xs opacity-70">${z.count} records</div>
        </div>`).join("")
      }</div>
      <p class="text-xs mt-3 opacity-70">Source: train.csv + later.csv. Industrial unit anomalies were normalized using the documented ×1000 correction.</p>`);
  }

  const correlations = Object.entries(d.feature_correlations_with_pm25_today)
    .map(([k, v]) => `<div class="flex justify-between gap-3 py-1"><span>${k}</span><b>${Number(v).toFixed(3)}</b></div>`).join("");

  const root = document.querySelector("main") || document.body;
  addPanel(root, "real-drift-insights", "Data Drift & Feature Correlations",
    `<p class="mb-2">Highest drift: <b>${d.most_drifted_feature}</b> · PSI ${Number(d.psi[d.most_drifted_feature]).toFixed(3)}</p>
     ${Object.entries(d.psi).map(([k,v]) => `<div class="flex justify-between py-1"><span>${k} PSI</span><b>${Number(v).toFixed(3)}</b></div>`).join("")}
     <hr class="my-3 opacity-20">${correlations}
     <p class="text-xs mt-2 opacity-70">${d.note}</p>`);
}

async function renderAction() {
  const d = await getData("/dashboard-data/action-guide");
  const section = document.getElementById("project-journey");
  const root = section?.parentElement || document.querySelector("main") || document.body;

  addPanel(root, "real-model-performance", "Verified Model Performance",
    `<div class="grid grid-cols-2 md:grid-cols-4 gap-3">
      <div><p class="text-xs opacity-70">Champion version</p><b class="text-2xl">V${d.champion_version}</b></div>
      <div><p class="text-xs opacity-70">V1 MAE</p><b class="text-2xl">${fmt(d.v1_mae)}</b></div>
      <div><p class="text-xs opacity-70">V2 MAE</p><b class="text-2xl">${fmt(d.v2_mae)}</b></div>
      <div><p class="text-xs opacity-70">Improvement</p><b class="text-2xl">${fmt(d.improvement_percent)}%</b></div>
    </div>
    <p class="mt-3 text-sm">Model: ${d.champion_model} · Decision: ${d.promotion_decision}</p>
    <hr class="my-3 opacity-20">
    <h4 class="font-semibold mb-2">MAE by zone</h4>
    ${Object.entries(d.zone_mae).map(([k,v]) => `<div class="flex justify-between py-1"><span>${k}</span><b>${fmt(v)}</b></div>`).join("")}
    <p class="mt-3 text-sm">Worst-served zone: <b>${d.worst_served_zone}</b></p>
    <p class="text-sm">Highest drift: <b>${d.highest_drift_feature}</b> · PSI ${Number(d.highest_drift_psi).toFixed(3)}</p>
    <p class="text-xs mt-2 opacity-70">MAE values are in µg/m³. Evaluation metrics are from the recorded V1/V2 check split.</p>`);
}

(async () => {
  try {
    const page = location.pathname;
    if (page === "/" || page.includes("home")) await renderHome();
    if (page.includes("city-insights")) await renderCity();
    if (page.includes("action-guide")) await renderAction();
  } catch (error) {
    console.error("AirSense dashboard data unavailable:", error);
  }
})();
