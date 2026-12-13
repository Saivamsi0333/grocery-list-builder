// Small helpers for the pages. All data goes through the JSON API, which does
// the real access checks on the server. Text from the model or the user is
// always inserted with textContent/value, never as HTML.
"use strict";

async function api(method, url, body) {
  const options = { method, headers: {} };
  if (body !== undefined) {
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }
  const response = await fetch(url, options);
  if (response.status === 401) {
    window.location.href = "/login"; // session ended (logged out or account deleted)
    throw new Error("Not signed in");
  }
  if (response.status === 204) return null;
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    let detail = data.detail;
    if (Array.isArray(detail)) detail = detail.map((d) => d.msg).join("; ");
    throw new Error(detail || `Request failed (HTTP ${response.status})`);
  }
  return data;
}

function show(el, text) {
  el.textContent = text;
  el.hidden = !text;
}

// ---------- new list page ----------

function el(tag, props = {}, children = []) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

function initGeneratePage() {
  const form = document.getElementById("generate-form");
  if (!form) return;
  const recipes = document.getElementById("recipes");
  const count = document.getElementById("char-count");
  const button = document.getElementById("generate-btn");
  const status = document.getElementById("status");
  const error = document.getElementById("error");
  const result = document.getElementById("result");
  const aislesBox = document.getElementById("aisles");
  const aisleOrder = JSON.parse(document.getElementById("aisle-order").textContent);
  let items = []; // the list being reviewed: {aisle, name, quantity, sources}
  let meta = null;

  recipes.addEventListener("input", () => (count.textContent = recipes.value.length));

  // One green "aisle sign" card per aisle, in store-walk order.
  function render() {
    const cards = aisleOrder
      .map((aisle, index) => ({ aisle, index, rows: items.filter((i) => i.aisle === aisle) }))
      .filter((group) => group.rows.length)
      .map((group) =>
        el("div", { className: "aisle" }, [
          el("div", { className: "aisle-sign" }, [
            el("span", { className: "aisle-num", textContent: group.index + 1 }),
            el("h3", { className: "aisle-name", textContent: group.aisle }),
          ]),
          ...group.rows.map(itemRow),
        ]),
      );
    aislesBox.replaceChildren(...cards);
  }

  function itemRow(item) {
    const name = el("input", { className: "item-name", value: item.name, maxLength: 100 });
    name.setAttribute("aria-label", "Item");
    name.addEventListener("input", () => (item.name = name.value));
    const qty = el("input", { className: "item-qty", value: item.quantity || "", maxLength: 60 });
    qty.setAttribute("aria-label", `Quantity of ${item.name}`);
    qty.addEventListener("input", () => (item.quantity = qty.value));
    const remove = el("button", { type: "button", className: "icon-btn", textContent: "×" });
    remove.setAttribute("aria-label", `Remove ${item.name}`);
    remove.addEventListener("click", () => {
      items = items.filter((i) => i !== item);
      render();
    });
    const children = [name, qty, remove];
    if (item.sources && item.sources.length) {
      children.push(el("span", { className: "from", textContent: item.sources.join(", ") }));
    }
    return el("div", { className: "aisle-row" }, children);
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    show(error, "");
    button.disabled = true;
    const started = Date.now();
    const tick = () =>
      show(status, `Asking the model… ${Math.round((Date.now() - started) / 1000)} s. It runs on a CPU, so this can take a minute.`);
    tick();
    const timer = setInterval(tick, 1000);
    try {
      const data = await api("POST", "/api/lists/generate", { recipes_text: recipes.value });
      meta = data;
      items = data.items.map((i) => ({ ...i }));
      render();
      const tokens =
        data.completion_tokens == null ? "" : ` · ${data.prompt_tokens} prompt + ${data.completion_tokens} output tokens`;
      document.getElementById("meta").textContent =
        `${data.items.length} items · ${data.model} on vLLM · ${(data.latency_ms / 1000).toFixed(1)} s${tokens}`;
      document.getElementById("truncated").hidden = !data.truncated;
      result.hidden = false;
      result.scrollIntoView({ behavior: "smooth" });
    } catch (err) {
      show(error, err.message);
    } finally {
      clearInterval(timer);
      show(status, "");
      button.disabled = false;
    }
  });

  document.getElementById("add-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const name = document.getElementById("add-name");
    const qty = document.getElementById("add-qty");
    if (!name.value.trim()) return name.focus();
    items.push({
      aisle: document.getElementById("add-aisle").value,
      name: name.value.trim(),
      quantity: qty.value.trim(),
      sources: [],
    });
    name.value = qty.value = "";
    render();
    name.focus();
  });

  document.getElementById("save-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    show(error, "");
    const toSave = items
      .map((i) => ({ ...i, name: i.name.trim(), quantity: (i.quantity || "").trim() }))
      .filter((i) => i.name);
    if (!toSave.length) return show(error, "The list has no items.");
    const saveButton = document.getElementById("save-btn");
    saveButton.disabled = true;
    try {
      const saved = await api("POST", "/api/lists", {
        title: document.getElementById("title").value,
        recipes_text: recipes.value,
        items: toSave,
        model_name: meta ? meta.model : null,
        latency_ms: meta ? meta.latency_ms : null,
      });
      window.location.href = `/lists/${saved.id}`;
    } catch (err) {
      show(error, err.message);
      saveButton.disabled = false;
    }
  });
}

// ---------- saved list page: tick items off while shopping (kept in this browser) ----------

function initShoppingList() {
  const list = document.querySelector(".shopping");
  if (!list) return;
  const storageKey = `grocery-list-${list.dataset.listId}`;
  const ticked = new Set(JSON.parse(localStorage.getItem(storageKey) || "[]"));
  const boxes = [...list.querySelectorAll("input[type=checkbox]")];
  const bar = document.getElementById("progress-bar");
  const text = document.getElementById("progress-text");
  function update() {
    const done = boxes.filter((b) => b.checked).length;
    bar.style.width = `${boxes.length ? (100 * done) / boxes.length : 0}%`;
    text.textContent = `${done} of ${boxes.length} in the cart`;
  }
  for (const box of boxes) {
    box.checked = ticked.has(box.dataset.key);
    box.addEventListener("change", () => {
      box.checked ? ticked.add(box.dataset.key) : ticked.delete(box.dataset.key);
      localStorage.setItem(storageKey, JSON.stringify([...ticked]));
      update();
    });
  }
  update();
}

// ---------- my lists and admin pages ----------

function initDeleteButtons() {
  for (const button of document.querySelectorAll("[data-delete-list]")) {
    button.addEventListener("click", async () => {
      if (!confirm("Delete this list?")) return;
      try {
        await api("DELETE", `/api/lists/${button.dataset.deleteList}`);
        window.location.reload();
      } catch (err) {
        alert(err.message);
      }
    });
  }
  for (const button of document.querySelectorAll("[data-delete-user]")) {
    button.addEventListener("click", async () => {
      if (!confirm(`Delete user ${button.dataset.username} and all of their lists?`)) return;
      try {
        await api("DELETE", `/api/admin/users/${button.dataset.deleteUser}`);
        window.location.reload();
      } catch (err) {
        alert(err.message);
      }
    });
  }
}

function initAdminPage() {
  const form = document.getElementById("create-user-form");
  if (!form) return;
  const error = document.getElementById("error");
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    show(error, "");
    try {
      await api("POST", "/api/admin/users", {
        username: document.getElementById("new-username").value.trim(),
        password: document.getElementById("new-password").value,
      });
      window.location.reload();
    } catch (err) {
      show(error, err.message);
    }
  });
}

initGeneratePage();
initShoppingList();
initDeleteButtons();
initAdminPage();
