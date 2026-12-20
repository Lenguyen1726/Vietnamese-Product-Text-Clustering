"use strict";
(() => {
  const $ = (selector) => document.querySelector(selector);
  let toastTimer;
  function announce(text) {
    clearTimeout(toastTimer);
    const el = $("#toast");
    el.textContent = text;
    el.hidden = false;
    toastTimer = setTimeout(() => {
      el.hidden = true;
    }, 2400);
  }
  document.querySelectorAll("form").forEach((form) =>
    form.addEventListener("submit", () => {
      $("#progress").hidden = false;
      form.setAttribute("aria-busy", "true");
    }),
  );
  const logo = $("#open-nav"),
    nav = $("#sidebar"),
    veil = $(".veil"),
    dismiss = $("#close-nav");
  const showMenu = (open) => {
    logo.setAttribute("aria-expanded", String(open));
    document.body.classList.toggle("mobile-open", open);
    veil.hidden = !open;
    $("main").inert = open;
    $(".mobile-head").inert = open;
    if (open) dismiss.focus();
    else logo.focus({ preventScroll: true });
  };
  logo.addEventListener("click", () => showMenu(true));
  dismiss.addEventListener("click", () => showMenu(false));
  veil.addEventListener("click", () => showMenu(false));
  matchMedia("(min-width: 1041px)").addEventListener("change", () => {
    if (!veil.hidden) showMenu(false);
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !veil.hidden) showMenu(false);
    if (
      e.key === "/" &&
      !e.ctrlKey &&
      !e.altKey &&
      !e.metaKey &&
      !e.target.closest("input, textarea, select") &&
      $("#quick-q")
    ) {
      e.preventDefault();
      $("#quick-q").focus();
    }
  });
  const store = "vietcluster.saved.train.v1";
  const savedPage = document.body.dataset.page === "saved";
  function read() {
    try {
      const raw = JSON.parse(localStorage.getItem(store) || "[]");
      return Array.isArray(raw)
        ? [...new Set(raw.filter((v) => typeof v === "string" && /^ct\d+$/.test(v)))].slice(0, 100)
        : [];
    } catch {
      return [];
    }
  }
  function sync(refresh = false) {
    const ids = read(),
      url = "/saved" + (ids.length ? "?ids=" + encodeURIComponent(ids.join(",")) : "");
    document.querySelectorAll("[data-total]").forEach((n) => (n.textContent = ids.length));
    document.querySelectorAll('[href^="/saved"]').forEach((el) => (el.href = url));
    document.querySelectorAll("[data-save]").forEach((el) => {
      const on = ids.includes(el.dataset.save);
      el.setAttribute("aria-pressed", String(on));
      el.title = on ? "Bỏ lưu" : "Lưu bài";
    });
    if (savedPage) {
      const incoming = new URLSearchParams(location.search).get("ids") || "";
      if (refresh && incoming !== ids.join(",")) {
        location.replace(url);
        return;
      }
      history.replaceState(null, "", url);
      if (refresh) return;
      document.querySelectorAll("[data-saved-list] .result").forEach((el) => {
        if (!ids.includes(el.querySelector("[data-save]").dataset.save)) el.remove();
      });
      $("[data-no-items]").hidden = Boolean($("[data-saved-list] .result"));
    }
  }
  document.addEventListener("click", (ev) => {
    const btn = ev.target.closest("[data-save]");
    if (!btn) return;
    const lid = btn.dataset.save,
      ids = read(),
      on = ids.includes(lid);
    if (!on && ids.length >= 100) {
      announce("Đã lưu 100 bài. Hãy bỏ lưu một bài để thêm mới.");
      return;
    }
    try {
      localStorage.setItem(store, JSON.stringify(on ? ids.filter((i) => i !== lid) : [lid, ...ids]));
    } catch {
      announce("Trình duyệt đang chặn lưu dữ liệu.");
      return;
    }
    sync();
    announce(on ? "Đã bỏ lưu bài đăng" : "Đã thêm vào danh sách Đã lưu");
  });
  window.addEventListener("pageshow", () => {
    $("#progress").hidden = true;
    document.querySelectorAll("form[aria-busy]").forEach((f) => f.removeAttribute("aria-busy"));
    sync(true);
  });
  window.addEventListener("storage", () => sync(true));
  sync(true);
  // Autocomplete never sends a term outside this server.
  for (const field of document.querySelectorAll("[data-suggest]")) {
    const list = document.getElementById(field.getAttribute("aria-controls"));
    let current = -1,
      timer,
      pending,
      data = [];
    function close() {
      list.hidden = true;
      current = -1;
      field.setAttribute("aria-expanded", "false");
      field.removeAttribute("aria-activedescendant");
    }
    function select(j) {
      const product = data[j];
      if (!product) return;
      if (field.name === "id") {
        field.value = product.id;
        field.focus();
        close();
      } else location.href = "/product?id=" + encodeURIComponent(product.id);
    }
    function mark() {
      Array.from(list.children).forEach((el, n) =>
        el.setAttribute("aria-selected", String(current === n)),
      );
      field.setAttribute("aria-activedescendant", list.id + "-" + current);
    }
    field.addEventListener("input", () => {
      if (pending) pending.abort();
      clearTimeout(timer);
      close();
      const q = field.value.trim();
      if (!q) return;
      timer = setTimeout(async () => {
        pending = new AbortController();
        try {
          const res = await fetch("/suggest?q=" + encodeURIComponent(q), { signal: pending.signal });
          if (!res.ok) return;
          const matches = await res.json();
          if (document.activeElement !== field || field.value.trim() !== q || !matches.length) return;
          data = matches;
          list.replaceChildren();
          matches.forEach((item, n) => {
            const li = document.createElement("li");
            li.setAttribute("role", "option");
            li.id = list.id + "-" + n;
            const desc = document.createElement("span");
            desc.textContent = item.name;
            const meta = document.createElement("small");
            meta.textContent = item.id + " · Cụm " + item.cluster;
            li.append(desc, meta);
            li.addEventListener("mousedown", (e) => e.preventDefault());
            li.addEventListener("click", () => select(n));
            list.append(li);
          });
          list.hidden = false;
          field.setAttribute("aria-expanded", "true");
          current = -1;
        } catch {
          close();
        }
      }, 150);
    });
    field.addEventListener("blur", () => setTimeout(close, 160));
    field.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        clearTimeout(timer);
        if (pending) pending.abort();
        close();
        return;
      }
      if (list.hidden) return;
      if (e.key === "Enter" && current >= 0) {
        e.preventDefault();
        select(current);
      }
      if (["ArrowDown", "ArrowUp"].includes(e.key)) {
        e.preventDefault();
        current =
          current === -1 && e.key === "ArrowUp"
            ? data.length - 1
            : (current + (e.key === "ArrowDown" ? 1 : -1) + data.length) % data.length;
        mark();
        list.children[current].scrollIntoView({ block: "nearest" });
      }
    });
  }
  document.querySelectorAll("[data-search-tab]").forEach((btn) =>
    btn.addEventListener("click", () => {
      const id = btn.dataset.searchTab;
      document
        .querySelectorAll("[data-search-tab]")
        .forEach((el) => el.setAttribute("aria-pressed", String(el === btn)));
      for (const el of document.querySelectorAll("[data-field]")) {
        el.hidden = el.dataset.field !== id;
        el.querySelector("input,textarea").disabled = el.hidden;
      }
      document.getElementById(id).focus();
    }),
  );
  document.querySelectorAll(".cloud-open").forEach((el) =>
    el.addEventListener("click", (ev) => {
      if (ev.ctrlKey || ev.metaKey || !window.HTMLDialogElement) return;
      ev.preventDefault();
      const dialog = document.createElement("dialog"),
        close = document.createElement("button"),
        img = el.querySelector("img").cloneNode();
      dialog.setAttribute("aria-label", img.alt);
      img.loading = "eager";
      close.textContent = "Đóng";
      close.addEventListener("click", () => dialog.close());
      dialog.addEventListener("click", (e) => {
        if (e.target === dialog) dialog.close();
      });
      dialog.addEventListener("close", () => {
        dialog.remove();
        el.focus();
      });
      dialog.append(close, img);
      document.body.append(dialog);
      dialog.showModal();
    }),
  );
})();
const unique = document.querySelector("[data-only-unique]");
if (unique)
  unique.addEventListener("click", () => {
    const on = unique.closest(".ranking").classList.toggle("unique");
    unique.setAttribute("aria-pressed", String(on));
  });
