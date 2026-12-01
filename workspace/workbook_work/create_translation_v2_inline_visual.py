
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
from pathlib import Path

import pandas as pd


source = Path("./outputs/Model_1(translation_v2_full_search/age_adjustment_curves.csv")
source = Path(str(source).replace("translation_v2_full_search/", "translation_v2_full_search)/"))
output = Path("external_input")
data = pd.read_csv(source, encoding="utf-8-sig")
records = data[["role", "method", "age", "age_multiplier"]].round({"age_multiplier": 4}).to_json(orient="records")

fragment = """<div id="npb-age-curves-v2">
  <h2>NPB age-adjustment candidates, 2019–2025 actual ages</h2>
  <div class="viz-row" id="npb-age-legend" aria-label="Age curve series"></div>
  <div id="npb-age-panels"></div>
</div>
<style>
#npb-age-curves-v2 { color: var(--foreground); }
#npb-age-curves-v2 h2 { font-weight: 500; margin: 0 0 8px; }
#npb-age-legend { justify-content: center; gap: 10px; margin-bottom: 4px; }
#npb-age-legend button { color: var(--foreground); }
#npb-age-legend .swatch { display:inline-block; width:14px; height:3px; margin-right:5px; vertical-align:middle; }
#npb-age-panels { display:grid; grid-template-columns: 1fr 1fr; gap: 16px; }
#npb-age-panels .plot { min-width:0; }
#npb-age-panels h3 { font-weight:500; margin:4px 0; text-align:center; }
#npb-age-panels svg { width:100%; display:block; }
#npb-age-panels text { fill: var(--foreground); font-size:12px; }
#npb-age-panels .grid line { stroke: var(--border); stroke-width:1; }
#npb-age-panels .domain, #npb-age-panels .tick line { stroke: var(--border); }
#npb-age-panels rect[data-chart-frame] { fill:none; stroke:var(--border); }
#npb-age-curves-v2 .tooltip { position:absolute; pointer-events:none; background:var(--popover); color:var(--popover-foreground); border:1px solid var(--border); padding:6px 8px; display:none; z-index:5; }
@media (max-width:600px) { #npb-age-panels { grid-template-columns:1fr; } }
</style>
<script src="https://cdn.jsdelivr.net/npm/d3@7.9.0/dist/d3.min.js"></script>
<script>
(() => {
  const root = document.getElementById("npb-age-curves-v2");
  const data = __DATA__;
  const methods = ["linear", "quadratic", "piecewise", "knn_comp", "bayesian_partial_pooling"];
  const labels = {linear:"Linear", quadratic:"Quadratic", piecewise:"Piecewise", knn_comp:"KNN comp", bayesian_partial_pooling:"Bayesian partial pooling"};
  const colors = ["--viz-series-1", "--viz-series-2", "--viz-series-3", "--viz-series-4", "--viz-series-5"];
  const visible = new Map(methods.map(m => [m, true]));
  const legend = root.querySelector("#npb-age-legend");
  methods.forEach((method, i) => {
    const button = document.createElement("button");
    button.type = "button";
    button.setAttribute("aria-pressed", "true");
    button.innerHTML = `<span class="swatch" style="background:var(${colors[i]})"></span>${labels[method]}`;
    button.addEventListener("click", () => {
      visible.set(method, !visible.get(method));
      button.setAttribute("aria-pressed", String(visible.get(method)));
      drawAll();
    });
    legend.appendChild(button);
  });
  const panels = root.querySelector("#npb-age-panels");
  const tooltip = document.createElement("div");
  tooltip.className = "tooltip";
  tooltip.setAttribute("role", "tooltip");
  root.appendChild(tooltip);
  ["batter", "pitcher"].forEach(role => {
    const panel = document.createElement("section");
    panel.className = "plot";
    panel.dataset.role = role;
    panel.innerHTML = `<h3>${role === "batter" ? "Batter" : "Pitcher"}</h3><svg role="img" aria-label="${role} age multiplier curves"><title>${role} age multiplier curves</title><desc>Five relative age multiplier estimates from age 18 to 45.</desc></svg>`;
    panels.appendChild(panel);
  });
  function draw(role) {
    const panel = panels.querySelector(`[data-role="${role}"]`);
    const svg = d3.select(panel.querySelector("svg"));
    const width = Math.max(320, panel.getBoundingClientRect().width || 360);
    const height = 330;
    const margin = {top:10, right:14, bottom:54, left:66};
    svg.attr("viewBox", `0 0 ${width} ${height}`);
    svg.selectAll("*").remove();
    const x = d3.scaleLinear().domain(d3.extent(data, d => d.age)).nice().range([margin.left, width-margin.right]);
    const roleData = data.filter(d => d.role === role);
    const yExtent = d3.extent(roleData, d => d.age_multiplier);
    const y = d3.scaleLinear().domain([Math.min(0.6, yExtent[0]-0.02), Math.max(1.02, yExtent[1]+0.01)]).range([height-margin.bottom, margin.top]);
    svg.append("rect").attr("data-chart-frame", "").attr("x", margin.left).attr("y", margin.top).attr("width", width-margin.left-margin.right).attr("height", height-margin.top-margin.bottom);
    svg.append("g").attr("class", "grid").attr("transform", `translate(${margin.left},0)`).call(d3.axisLeft(y).ticks(5).tickSize(-(width-margin.left-margin.right)).tickFormat(""));
    const xTicks = width < 420 ? 4 : 7;
    svg.append("g").attr("transform", `translate(0,${height-margin.bottom})`).call(d3.axisBottom(x).ticks(xTicks).tickFormat(d3.format("d")));
    svg.append("g").attr("transform", `translate(${margin.left},0)`).call(d3.axisLeft(y).ticks(5).tickFormat(d3.format(".2f")));
    svg.append("text").attr("class", "axis-title").attr("data-axis", "x").attr("x", (margin.left+width-margin.right)/2).attr("y", height-12).attr("text-anchor", "middle").text("Age (years)");
    svg.append("text").attr("class", "axis-title").attr("data-axis", "y").attr("transform", "rotate(-90)").attr("x", -(margin.top+height-margin.bottom)/2).attr("y", 16).attr("text-anchor", "middle").text("Relative multiplier (peak = 1.0)");
    const line = d3.line().x(d => x(d.age)).y(d => y(d.age_multiplier));
    methods.forEach((method, i) => {
      if (!visible.get(method)) return;
      const series = roleData.filter(d => d.method === method).sort((a,b) => a.age-b.age);
      svg.append("path").datum(series).attr("fill", "none").attr("stroke", `var(${colors[i]})`).attr("stroke-width", 2).attr("d", line);
    });
    const guide = svg.append("line").attr("data-chart-hover-guide", "").attr("y1", margin.top).attr("y2", height-margin.bottom).attr("stroke", "var(--border)").attr("stroke-width", 1).style("display", "none");
    const markers = new Map();
    methods.forEach((method, i) => markers.set(method, svg.append("circle").attr("data-chart-hover-marker", "").attr("r", 4).attr("fill", `var(${colors[i]})`).style("display", "none")));
    svg.append("rect").attr("data-chart-hit", "").attr("data-chart-hover-overlay", "cross-series").attr("x", margin.left).attr("y", margin.top).attr("width", width-margin.left-margin.right).attr("height", height-margin.top-margin.bottom).attr("fill", "transparent")
      .on("mousemove", event => {
        const [px] = d3.pointer(event);
        const age = Math.max(18, Math.min(45, x.invert(px)));
        guide.attr("x1", x(age)).attr("x2", x(age)).style("display", null);
        const rows = [];
        methods.forEach(method => {
          const marker = markers.get(method);
          if (!visible.get(method)) { marker.style("display", "none"); return; }
          const series = roleData.filter(d => d.method === method).sort((a,b)=>a.age-b.age);
          const idx = d3.bisector(d => d.age).center(series, age);
          const point = series[idx];
          marker.attr("cx", x(age)).attr("cy", y(point.age_multiplier)).style("display", null);
          rows.push(`${labels[method]}: ${point.age_multiplier.toFixed(3)}`);
        });
        tooltip.innerHTML = `<strong>Age ${age.toFixed(1)}</strong><br>${rows.join("<br>")}`;
        tooltip.style.display = "block";
        tooltip.style.left = `${Math.min(root.clientWidth-190, event.offsetX+14)}px`;
        tooltip.style.top = `${event.offsetY+48}px`;
      }).on("mouseleave", () => { guide.style("display", "none"); markers.forEach(m => m.style("display", "none")); tooltip.style.display = "none"; });
  }
  function drawAll() { ["batter", "pitcher"].forEach(draw); }
  const observer = new ResizeObserver(drawAll);
  observer.observe(root);
  drawAll();
})();
</script>
""".replace("__DATA__", records)

output.write_text(fragment, encoding="utf-8")
print(output)
