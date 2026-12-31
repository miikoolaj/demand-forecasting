// One small line chart for the whole page: lines, a crosshair with all values, arrow keys, no libraries.

const SVG = "http://www.w3.org/2000/svg";

function draw(parent, name, attributes = {}, text = "") {
  const node = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (text) node.textContent = text;
  parent.append(node);
  return node;
}

function niceTicks(low, high, count) {
  const rough = (high - low) / count;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => s >= rough);
  const ticks = [];
  for (let t = Math.ceil(low / step) * step; t <= high + 1e-9; t += step) ticks.push(Number(t.toFixed(6)));
  return ticks;
}

/* series: [{name, values (null = no point), className}], all of the length of xLabels */
function lineChart(box, { series, xLabels, xTicks, formatY, shade, zero, label, start }) {
  const width = Math.max(box.clientWidth, 280);
  const height = width < 480 ? 230 : 320;
  const margin = { top: 12, right: 12, bottom: 26, left: 44 };
  const last = xLabels.length - 1;
  const known = series.flatMap((s) => s.values).filter((v) => v !== null);
  const spread = Math.max(...known) - Math.min(...known) || 1;
  const low = zero ? 0 : Math.min(...known) - 0.05 * spread;
  const high = Math.max(...known, zero ? 1 : -Infinity) + 0.05 * spread;
  const x = (i) => margin.left + (i / last) * (width - margin.left - margin.right);
  const y = (v) => height - margin.bottom - ((v - low) / (high - low)) * (height - margin.top - margin.bottom);

  box.replaceChildren();
  const legend = document.createElement("div");
  legend.className = "legend";
  for (const s of series) legend.append(key(s));
  if (shade) legend.append(key({ name: shade.name, className: "shaded" }));
  const svg = draw(box, "svg", {
    viewBox: `0 0 ${width} ${height}`, role: "img", tabindex: 0, "aria-label": label,
  });
  box.prepend(legend);

  if (shade) {
    draw(svg, "rect", {
      class: "shade", x: x(shade.from), width: x(shade.to) - x(shade.from),
      y: margin.top, height: height - margin.top - margin.bottom,
    });
  }
  for (const t of niceTicks(low, high, 4)) {
    draw(svg, "line", { class: "grid", x1: margin.left, x2: width - margin.right, y1: y(t), y2: y(t) });
    draw(svg, "text", { class: "tick", x: margin.left - 8, y: y(t) + 4, "text-anchor": "end" }, formatY(t));
  }
  for (const [i, text] of xTicks) {
    draw(svg, "text", { class: "tick", x: x(i), y: height - 8, "text-anchor": "middle" }, text);
  }
  for (const s of series) {
    const path = s.values.map((v, i) => (v === null ? "" : `${i && s.values[i - 1] !== null ? "L" : "M"}${x(i)} ${y(v)}`));
    draw(svg, "path", { class: `line ${s.className}`, d: path.join("") });
  }

  const cross = draw(svg, "line", { class: "cross", y1: margin.top, y2: height - margin.bottom });
  const dots = series.map((s) => draw(svg, "circle", { class: `dot ${s.className}`, r: 4.5 }));
  const tip = document.createElement("div");
  tip.className = "tip";
  box.append(tip);
  let current = start ?? last;

  function show(i) {
    current = Math.min(Math.max(i, 0), last);
    cross.setAttribute("x1", x(current));
    cross.setAttribute("x2", x(current));
    const title = document.createElement("div");
    title.textContent = xLabels[current];
    tip.replaceChildren(title);
    series.forEach((s, n) => {
      const value = s.values[current];
      dots[n].style.display = value === null ? "none" : "";
      if (value === null) return;
      dots[n].setAttribute("cx", x(current));
      dots[n].setAttribute("cy", y(value));
      tip.append(key(s, formatY(value, true)));
    });
    box.classList.add("active");
    const left = (x(current) / width) * box.clientWidth;
    tip.style.left = `${Math.min(Math.max(left - tip.offsetWidth / 2, 0), box.clientWidth - tip.offsetWidth)}px`;
  }
  const hide = () => box.classList.remove("active");
  svg.addEventListener("pointermove", (event) => {
    const bounds = svg.getBoundingClientRect();
    const position = ((event.clientX - bounds.left) / bounds.width) * width;
    show(Math.round(((position - margin.left) / (width - margin.left - margin.right)) * last));
  });
  svg.addEventListener("pointerleave", hide);
  svg.addEventListener("focus", () => show(current));
  svg.addEventListener("blur", hide);
  svg.addEventListener("keydown", (event) => {
    const move = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
    if (!move) return;
    event.preventDefault();
    show(current + move);
  });
}

function key(series, value = "") {
  const row = document.createElement("span");
  row.className = "key";
  const line = document.createElement("i");
  line.className = series.className;
  row.append(line);
  if (value) {
    const strong = document.createElement("strong");
    strong.textContent = value;
    row.append(strong, " ");
  }
  row.append(series.name);
  return row;
}

function table(box, head, rows) {
  const node = document.createElement("table");
  for (const [i, cells] of [head, ...rows].entries()) {
    const row = node.insertRow();
    for (const text of cells) {
      const cell = document.createElement(i ? "td" : "th");
      cell.textContent = text;
      row.append(cell);
    }
  }
  box.replaceChildren(node);
}
