"use strict";
/* Read the CSV means verbatim. Lines join consecutive K values, without smoothing. */
document.querySelectorAll("[data-lines]").forEach((root) => {
  const all = JSON.parse(root.dataset.lines);
  const $ = (key) => root.querySelector(key);
  const group = $("#group"),
    measure = $("#measure"),
    legend = $(".legend"),
    plot = $(".plot");
  const preview = root.classList.contains("preview");
  const base = $("#baseline-k"),
    readout = $(".readout"),
    table = $("[data-table]");
  const colors = ["#5c53e6", "#008d80", "#d86823"];
  const notes = [
    "Silhouette cosine càng cao thì cụm càng chặt và tách biệt theo chỉ số này.",
    "Compactness là trung bình khoảng cách cosine trong cụm. Giá trị thấp hơn tốt hơn.",
    "Separation là trung bình khoảng cách cosine tới cụm khác gần nhất. Giá trị cao hơn tốt hơn.",
    "Tỷ lệ bài có Silhouette âm giúp tìm những điểm cần xem lại. Chênh lệch tính theo điểm phần trăm.",
    "Số bài có Silhouette âm được lấy trung bình qua các lần chạy. Nhóm chưa có nhãn thật để kết luận bài bị gán sai.",
  ];
  const html = (tag, text, cls = "") => {
    const el = document.createElement(tag);
    el.textContent = text;
    el.className = cls;
    return el;
  };
  function svg(parent, tag, attrs, text) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, val] of Object.entries(attrs)) el.setAttribute(key, String(val));
    if (text !== undefined) el.textContent = text;
    if (parent) parent.append(el);
    return el;
  }
  const tick = (v, step) => {
    const val = metric === 3 ? v * 100 : v,
      unit = metric === 3 ? step * 100 : step;
    let dec = 0;
    while (dec < 6 && Math.abs(Math.round(unit * 10 ** dec) - unit * 10 ** dec) > 1e-6) dec++;
    return (Math.abs(val) < 1e-9 ? 0 : val).toFixed(dec) + (metric === 3 ? "%" : "");
  };
  const fmt = (v) =>
    metric === 3 ? (100 * v).toFixed(2) + "%" : v.toFixed(metric === 4 ? 2 : preview ? 4 : 6);
  const at = (s, k) => s.points[k - 2];
  let metric = 0,
    selected = Number(root.dataset.k),
    fixed = selected,
    hidden = new Set();
  let series = [],
    geom,
    labelKey;
  function update(k) {
    selected = Math.min(10, Math.max(2, k));
    const selectedLabel = "K = " + selected;
    const guide = $(".guide-line");
    if (guide) {
      guide.setAttribute("x1", geom.x(selected));
      guide.setAttribute("x2", geom.x(selected));
      plot
        .querySelectorAll("[data-point]")
        .forEach((n) => n.setAttribute("r", Number(n.dataset.point) === selected ? 5 : 3.4));
      plot
        .querySelectorAll("[data-tick]")
        .forEach((n) => n.classList.toggle("marked", Number(n.dataset.tick) === selected));
    }
    const values = [html("b", selectedLabel)],
      changes = [];
    series.forEach((s, j) => {
      if (hidden.has(s.code)) return;
      const val = at(s, selected).y[metric];
      const row = html("span", s[labelKey] + " ");
      row.style.setProperty("--series", colors[j]);
      row.append(html("strong", fmt(val)));
      values.push(row);
      if (base) {
        const diff = val - at(s, Number(base.value)).y[metric];
        const better = ([0, 2].includes(metric) ? 1 : -1) * diff;
        const str =
          (diff > 0 ? "+" : "") + (metric === 3 ? (100 * diff).toFixed(2) + " đpt" : fmt(diff));
        const delta = html("span", s[labelKey] + " ");
        delta.append(html("b", str, better > 0 ? "gain" : better < 0 ? "loss" : ""));
        changes.push(delta);
      }
    });
    readout.replaceChildren(...values);
    if (base) $(".diff").replaceChildren(html("strong", selectedLabel), ...changes);
    plot.setAttribute("aria-valuenow", selected);
    plot.setAttribute("aria-valuetext", values.map((el) => el.textContent).join(", "));
  }
  function render() {
    const width = plot.clientWidth;
    if (width < 120) return;
    const height = plot.clientHeight,
      L = width < 480 ? 44 : 53,
      R = 16,
      T = 16,
      B = 34;
    const vals = series.flatMap((s) => s.points.map((p) => p.y[metric]));
    const minimum = Math.min(...vals),
      maximum = Math.max(...vals);
    const raw = (maximum - minimum || 1) / 4.2,
      power = 10 ** Math.floor(Math.log10(raw));
    const step = ([1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find((m) => m * power >= raw) || 10) * power;
    const low = Math.floor(minimum / step) * step,
      high = Math.ceil(maximum / step) * step;
    const x = (k) => L + ((k - 2) * (width - L - R)) / 8,
      y = (v) => T + ((high - v) * (height - T - B)) / (high - low || 1);
    geom = { x, L, R, width };
    const chart = svg(null, "svg", {
      viewBox: "0 0 " + width + " " + height,
      width: "100%",
      height,
      "aria-hidden": "true",
    });
    for (let i = 0; i <= Math.round((high - low) / step); i++) {
      const v = low + i * step,
        pos = y(v);
      svg(chart, "line", {
        x1: L,
        x2: width - R,
        y1: pos,
        y2: pos,
        stroke: "#e5e8f0",
        "stroke-dasharray": i ? "3 4" : "",
      });
      svg(chart, "text", { x: L - 9, y: pos + 4, "text-anchor": "end", class: "axis" }, tick(v, step));
    }
    for (let k = 2; k <= 10; k++)
      svg(
        chart,
        "text",
        { x: x(k), y: height - 10, "text-anchor": "middle", "data-tick": k, class: "axis" },
        k,
      );
    svg(chart, "text", { x: L - 10, y: height - 10, "text-anchor": "end", class: "axis" }, "K");
    svg(chart, "line", {
      class: "guide-line",
      y1: T,
      y2: height - B,
      stroke: "#8d91aa",
      "stroke-dasharray": "4 4",
    });
    series.forEach((s, j) => {
      if (hidden.has(s.code)) return;
      const points = s.points.map((p) => x(p.k) + "," + y(p.y[metric])).join(" ");
      svg(chart, "polyline", {
        points,
        fill: "none",
        stroke: colors[j],
        "stroke-width": 2.65,
        "stroke-linejoin": "round",
        "stroke-dasharray": ["", "7 4", "2 4"][j],
      });
      for (const p of s.points)
        svg(chart, "circle", {
          cx: x(p.k),
          cy: y(p.y[metric]),
          r: 3.4,
          fill: "white",
          stroke: colors[j],
          "stroke-width": 2.4,
          "data-point": p.k,
        });
    });
    plot.replaceChildren(chart);
    update(selected);
  }
  function buildTable() {
    if (!table) return;
    const wrap = html("div", "", "tablewrap");
    wrap.tabIndex = 0;
    wrap.setAttribute("role", "region");
    wrap.setAttribute("aria-label", "Giá trị Dev theo K");
    const t = document.createElement("table"),
      tr = t.createTHead().insertRow();
    for (const v of ["K", ...series.map((s) => s.code + " · " + s[labelKey])]) {
      const h = html("th", v);
      h.scope = "col";
      tr.append(h);
    }
    const body = t.createTBody();
    for (let k = 2; k <= 10; k++) {
      const row = body.insertRow();
      row.insertCell().textContent = k;
      series.forEach((s) => {
        const p = at(s, k),
          std = p.sd[metric];
        row.insertCell().textContent =
          fmt(p.y[metric]) + (std === null ? "" : " ± " + fmt(std)) + " (n=" + p.n + ")";
      });
    }
    wrap.append(t);
    table.replaceChildren(wrap);
  }
  function change() {
    const [field, value] = (group ? group.value : root.dataset.fixed).split("|");
    metric = measure ? Number(measure.value) : 0;
    labelKey = field === "vector" ? "algorithm" : "vector";
    series = all.filter((s) => s[field] === value);
    hidden.clear();
    legend.replaceChildren();
    series.forEach((s, j) => {
      const b = html("button", (preview ? "" : s.code + " · ") + s[labelKey], "legend-button");
      b.type = "button";
      b.style.setProperty("--series", colors[j]);
      b.setAttribute("aria-pressed", "true");
      b.addEventListener("click", () => {
        if (hidden.has(s.code)) hidden.delete(s.code);
        else if (hidden.size < series.length - 1) hidden.add(s.code);
        else return;
        b.setAttribute("aria-pressed", String(!hidden.has(s.code)));
        for (const el of legend.children)
          el.setAttribute(
            "aria-disabled",
            String(hidden.size === series.length - 1 && el.getAttribute("aria-pressed") === "true"),
          );
        selected = fixed;
        render();
      });
      legend.append(b);
    });
    if (!preview) {
      $("[data-method]").textContent = value;
      $("[data-definition]").textContent = notes[metric];
    }
    buildTable();
    selected = fixed;
    render();
  }
  function coords(e) {
    return (
      2 +
      Math.round(
        ((e.clientX - plot.getBoundingClientRect().left - geom.L) / (geom.width - geom.L - geom.R)) * 8,
      )
    );
  }
  plot.addEventListener("pointermove", (e) => {
    if (geom && e.pointerType === "mouse" && coords(e) !== selected) update(coords(e));
  });
  plot.addEventListener("pointerleave", () => update(fixed));
  plot.addEventListener("click", (e) => {
    if (geom) {
      update(coords(e));
      fixed = selected;
    }
  });
  plot.addEventListener("keydown", (e) => {
    if (!["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Home", "End"].includes(e.key)) return;
    e.preventDefault();
    update(
      e.key === "Home"
        ? 2
        : e.key === "End"
          ? 10
          : selected + (["ArrowRight", "ArrowUp"].includes(e.key) ? 1 : -1),
    );
    fixed = selected;
  });
  if (group) group.addEventListener("change", change);
  if (measure) measure.addEventListener("change", change);
  if (base) base.addEventListener("change", () => update(fixed));
  change();
  window.addEventListener("pageshow", change);
  new ResizeObserver(render).observe(plot);
});
