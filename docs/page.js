const { history: HISTORY, coveredDays: COVERED, serviceLevels, margin, served, stock, products } = window.DEMO;
const $ = (id) => document.getElementById(id);

const NAMES = { smoothing: "Exponential smoothing", lightgbm: "LightGBM", chronos: "Chronos-3" };
const STORES = { CA_1: "California (CA_1)", TX_1: "Texas (TX_1)", WI_1: "Wisconsin (WI_1)" };
const EXAMPLES = [
  ["a steady seller", "CA_1", "FOODS_3_586"],
  ["a slow seller", "CA_1", "HOUSEHOLD_2_118"],
  ["an empty shelf", "CA_1", "FOODS_3_362"],
];

const firstDay = new Date(`${window.DEMO.firstDay}T00:00:00Z`);
const day = (i) => new Date(firstDay.getTime() + i * 86_400_000);
const shortDate = (i) => day(i).toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" });
const longDate = (i) =>
  day(i).toLocaleDateString("en-GB", { weekday: "short", day: "numeric", month: "short", timeZone: "UTC" });
const sum = (values) => values.reduce((a, b) => a + b, 0);
const units = (n) => `${n.toLocaleString("en-US")} ${n === 1 ? "unit" : "units"}`;
const dollars = (n) => `$${n.toLocaleString("en-US")}`;

let product = products[0];

function fillProducts() {
  const groups = new Map();
  for (const p of products.filter((p) => p.store === $("store").value)) {
    const department = p.item.slice(0, -4);
    if (!groups.has(department)) groups.set(department, []);
    groups.get(department).push(p.item);
  }
  $("item").replaceChildren(
    ...[...groups].sort().map(([department, items]) => {
      const group = document.createElement("optgroup");
      group.label = department.toLowerCase().replace("_", " ");
      group.append(...items.sort().map((item) => new Option(item, item)));
      return group;
    }),
  );
}

function choose(store, item) {
  $("store").value = store;
  fillProducts();
  $("item").value = item;
  product = products.find((p) => p.store === store && p.item === item);
  // Start with a typical situation: about four days of sales on the shelf.
  $("on-hand").value = Math.round((4 * sum(product.sales.slice(HISTORY - 28, HISTORY))) / 28);
  $("on-way").value = 0;
  update();
}

function targetLevel() {
  const expected = sum(product.forecast.slice(0, COVERED));
  const level = Math.ceil(Math.max(expected + margin[$("level").value] * product.spread, 0) - 1e-6);
  return { expected, level };
}

function update() {
  const { expected, level } = targetLevel();
  const have = Math.max(+$("on-hand").value || 0, 0) + Math.max(+$("on-way").value || 0, 0);
  $("level-text").textContent = `${Math.round(serviceLevels[$("level").value] * 100)}%`;
  $("order").textContent = units(Math.max(level - have, 0));
  $("expected").textContent = expected.toFixed(1);
  $("margin").textContent = `${level >= expected ? "+" : "\u2212"} ${Math.abs(level - expected).toFixed(1)}`;
  $("have").textContent = `\u2212 ${have}`;

  const sold = sum(product.sales.slice(HISTORY, HISTORY + COVERED));
  $("verdict").textContent =
    `In those ten days the store sold ${units(sold)}. ` +
    (Math.max(level, have) >= sold ? "The stock would have lasted." : "The stock would have run out.");
}

function drawSales() {
  const total = product.sales.length;
  const forecast = product.sales.map((_, i) => (i < HISTORY ? null : product.forecast[i - HISTORY]));
  const xTicks = [];
  for (let i = 0; i < total; i += $("sales-chart").clientWidth < 480 ? 21 : 14) xTicks.push([i, shortDate(i)]);
  lineChart($("sales-chart"), {
    series: [
      { name: "Sold", values: product.sales, className: "sold" },
      { name: "Forecast", values: forecast, className: "chronos" },
    ],
    xLabels: product.sales.map((_, i) => longDate(i)),
    xTicks: xTicks.slice(1),
    formatY: (v, exact) => (exact && !Number.isInteger(v) ? v.toFixed(1) : String(v)),
    shade: { from: HISTORY, to: HISTORY + COVERED - 1, name: "Ten days covered by this order" },
    zero: true,
    start: HISTORY,
    label: `Daily sales of ${product.item} and the forecast for four weeks. The shaded days are covered by the order.`,
  });
  const quiet = product.sales.map((v) => (v ? "s" : "0")).join("").split("s");
  const longest = Math.max(...quiet.map((run) => run.length));
  $("gap").hidden = longest < 7 || sum(product.sales) < 2 * total;
  $("gap").textContent =
    `${longest} days in a row without a sale most likely mean an empty shelf. The data does not mark such days.`;
  table(
    $("sales-table"),
    ["Day", "Sold", "Forecast"],
    product.sales.map((v, i) => [longDate(i), v, forecast[i] === null ? "" : forecast[i].toFixed(1)]),
  );
}

function drawStock() {
  const at = served.indexOf(0.95);
  const less = 1 - stock.chronos[at] / stock.smoothing[at];
  $("saving").textContent =
    `Eight weeks of orders for all 9,147 products of the three stores. To serve 95% of demand, orders based on ` +
    `Chronos-3 need ${dollars(stock.chronos[at])} of stock, ${(less * 100).toFixed(1)}% less than with ` +
    `exponential smoothing, the best simple method.`;
  const percent = (v) => `${+(v * 100).toFixed(1)}%`;
  lineChart($("stock-chart"), {
    series: Object.keys(NAMES).map((n) => ({ name: NAMES[n], values: stock[n], className: n })),
    xLabels: served.map((v) => `${percent(v)} of demand served`),
    xTicks: served.flatMap((v, i) => (Math.round(v * 1000) % 20 ? [] : [[i, percent(v)]])),
    formatY: (v, exact) => (exact ? dollars(v) : `$${v / 1000}K`),
    start: at,
    label: "Value of the stock needed for each share of demand served, for three forecasting methods.",
  });
  table(
    $("stock-table"),
    ["Demand served", ...Object.values(NAMES)],
    served.map((v, i) => [percent(v), ...Object.keys(NAMES).map((n) => dollars(stock[n][i]))]),
  );
}

$("store").append(...Object.entries(STORES).map(([value, name]) => new Option(name, value)));
for (const [name, store, item] of EXAMPLES) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = name;
  button.addEventListener("click", () => {
    choose(store, item);
    drawSales();
  });
  $("examples").append(" ", button);
}
$("level").value = serviceLevels.indexOf(0.95);
$("store").addEventListener("change", () => {
  fillProducts();
  choose($("store").value, $("item").value);
  drawSales();
});
$("item").addEventListener("change", () => {
  choose($("store").value, $("item").value);
  drawSales();
});
$("inputs").addEventListener("input", update);
for (const form of [$("inputs"), $("controls")]) form.addEventListener("submit", (event) => event.preventDefault());

choose(EXAMPLES[0][1], EXAMPLES[0][2]);
const redraw = () => {
  drawSales();
  drawStock();
};
redraw();
let width = document.body.clientWidth;
addEventListener("resize", () => {
  if (document.body.clientWidth === width) return;
  width = document.body.clientWidth;
  redraw();
});
