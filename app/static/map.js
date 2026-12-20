"use strict";
(() => {
  const scope = document.querySelector(".workspace");
  const map = scope.querySelector(".islands");
  const ctx = map.querySelector("canvas").getContext("2d");
  const groups = Array.from(map.querySelectorAll("[data-c]"));
  const details = Array.from(scope.querySelectorAll("[data-detail]"));
  const switches = scope.querySelectorAll("[data-mode]");
  const expand = scope.querySelector("[data-expand]");
  const sections = scope.querySelectorAll("[data-tab]");
  const hint = scope.querySelector(".map-note span");
  const mapNote = hint.textContent;
  let selected = groups[0].dataset.c;
  let regions = [];
  // Normalised positions by cluster size. They carry no metric information.
  const wide = [
    [0.403, 0.38],
    [0.791, 0.669],
    [0.193, 0.773],
    [0.706, 0.215],
    [0.132, 0.235],
    [0.508, 0.821],
  ];
  const narrow = [
    [0.295, 0.438],
    [0.755, 0.565],
    [0.212, 0.81],
    [0.717, 0.174],
    [0.219, 0.123],
    [0.68, 0.87],
  ];
  const isSmall = () => map.clientWidth < 490;
  const choose = (id, user = false) => {
    selected = id;
    for (const g of groups) {
      const on = g.dataset.c === id;
      g.setAttribute("aria-pressed", String(on));
      g.setAttribute("role", "button");
    }
    for (const pane of details) pane.hidden = pane.dataset.detail !== id;
    if (user) {
      history.replaceState(null, "", "#cum-" + id);
      if (window.innerWidth <= 700 && !scope.classList.contains("expanded")) {
        const end = scope.querySelector(".focus-panel").getBoundingClientRect().bottom;
        if (end > window.innerHeight)
          window.scrollBy({
            top: Math.min(end - window.innerHeight + 12, map.getBoundingClientRect().bottom - 72),
            behavior: "auto",
          });
      }
    }
  };
  const draw = () => {
    if (map.classList.contains("listing")) return;
    const w = map.clientWidth,
      h = map.clientHeight;
    if (!w || !h) return;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    ctx.canvas.width = w * ratio;
    ctx.canvas.height = h * ratio;
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    let seed = 2537;
    const random = () => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      return seed / 4294967296;
    };
    regions = groups.map((group, j) => {
      const [u, v] = (isSmall() ? narrow : wide)[j];
      const x = w * u,
        y = h * v;
      const count = +group.dataset.n;
      const scale = Math.sqrt(count / +groups[0].dataset.n);
      const rx = w * (isSmall() ? 0.213 : 0.185) * scale;
      const ry = h * (isSmall() ? 0.17 : 0.282) * scale;
      const color = getComputedStyle(group).getPropertyValue("--dot").trim();
      group.style.setProperty("--x", x + "px");
      group.style.setProperty("--y", y + "px");
      // One dot per saved Train record. The seed keeps the illustration stable on resize.
      const unit = Math.min(1.48, Math.sqrt((rx * ry) / count) / 4.22);
      for (let n = 0; n < count; n++) {
        const angle = n * 2.399963 + random() * 0.11;
        const warp = 1 + 0.084 * Math.cos(3 * angle + j) + 0.085 * Math.sin(5 * angle + j + 0.7);
        const r = Math.sqrt((n + 0.5) / count) * warp * (0.78 + 0.35 * random());
        const dx = Math.cos(angle) * r,
          dy = Math.sin(angle) * r;
        const px = x + rx * (dx + dy * 0.16 * Math.cos(j + 1));
        const py = y + ry * (dy - dx * 0.17 * Math.sin(j + 2));
        const radius = (1.84 + random() * 1.86) * unit;
        ctx.beginPath();
        ctx.fillStyle = color;
        ctx.globalAlpha = Math.max(0.27, 0.67 + random() * 0.44 - r * r * 0.32);
        ctx.arc(
          Math.max(radius, Math.min(w - radius, px)),
          Math.max(radius, Math.min(h - radius, py)),
          radius,
          0,
          Math.PI * 2,
        );
        ctx.fill();
      }
      ctx.globalAlpha = 1;
      return { x, y, rx, ry, id: group.dataset.c };
    });
  };
  const mode = (value) => {
    map.classList.toggle("listing", value === "list");
    for (const el of switches) el.setAttribute("aria-pressed", String(el.dataset.mode === value));
    hint.textContent =
      value === "list" ? "Chọn một cụm để xem bài đăng đại diện và WordCloud." : mapNote;
    draw();
  };
  const region = (e) => {
    const b = map.getBoundingClientRect(),
      x = e.clientX - b.left,
      y = e.clientY - b.top;
    return regions.find((r) => Math.hypot((x - r.x) / r.rx, (y - r.y) / r.ry) < 1.08);
  };
  ctx.canvas.addEventListener("pointermove", (e) => {
    ctx.canvas.style.cursor = region(e) ? "pointer" : "default";
  });
  ctx.canvas.addEventListener("click", (e) => {
    const r = region(e);
    if (r) choose(r.id, true);
  });
  groups.forEach((g) => {
    g.addEventListener("click", (e) => {
      if (!e.ctrlKey && !e.metaKey) {
        e.preventDefault();
        choose(g.dataset.c, true);
      }
    });
    g.addEventListener("keydown", (e) => {
      if (e.key === " ") {
        e.preventDefault();
        g.click();
      }
    });
  });
  for (const sw of switches) sw.addEventListener("click", () => mode(sw.dataset.mode));
  for (const el of sections)
    el.addEventListener("click", () => {
      const isCloud = el.dataset.tab === "cloud";
      sections.forEach((btn) =>
        btn.setAttribute("aria-pressed", String(btn.dataset.tab === el.dataset.tab)),
      );
      details.forEach((pane) => {
        pane.querySelector(".examples").hidden = isCloud;
        pane.querySelector(".word-preview").hidden = !isCloud;
      });
    });
  expand.addEventListener("click", () => {
    const open = scope.classList.toggle("expanded");
    expand.setAttribute("aria-pressed", String(open));
    expand.setAttribute("aria-label", open ? "Thu nhỏ sơ đồ" : "Phóng to sơ đồ");
    if (open) scope.scrollIntoView({ block: "start" });
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && scope.classList.contains("expanded")) {
      expand.click();
      expand.focus();
    }
  });
  const hash = location.hash.replace("#cum-", "");
  choose(groups.some((g) => g.dataset.c === hash) ? hash : selected);
  if (groups.length === wide.length) mode("map");
  else {
    mode("list");
    scope.querySelector('[data-mode="map"]').hidden = true;
  }
  new ResizeObserver(draw).observe(map);
})();
