"use strict";

const byId = id => document.getElementById(id);
const show = (id, visible) => { byId(id).hidden = !visible; };
const text = (id, value) => { byId(id).textContent = value ?? ""; };

let token = "";
let queue = { pending: [], disputes: [] };
let active = null;
let sourceIndex = 0;
let pageNumber = 1;
let pageCount = 1;
let imageUrl = null;
let selection = 0;
let pageRequest = 0;
let openedAt = null;

function node(tag, value, cssClass) {
  const element = document.createElement(tag);
  if (value !== undefined) element.textContent = value;
  if (cssClass) element.className = cssClass;
  return element;
}

async function api(url, options = {}, raw = false) {
  const headers = new Headers(options.headers);
  if (token) headers.set("Authorization", "Bearer " + token);
  if (options.body) headers.set("Content-Type", "application/json");
  const response = await fetch(url, { ...options, headers, cache: "no-store" });
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    const exception = new Error(typeof error.detail === "string"
      ? error.detail : (error.detail?.[0]?.msg || "请求失败"));
    exception.status = response.status;
    throw exception;
  }
  return raw ? response : response.json();
}

function notice(message, error = false) {
  text("notification", message);
  show("notification", Boolean(message));
  byId("notification").classList.toggle("error", error);
}

function listItems(id, items) {
  const list = byId(id);
  list.replaceChildren();
  for (const item of items) {
    const button = node("button");
    button.type = "button";
    const selected = active?.type === item.type && active?.id === item.id;
    if (selected) button.setAttribute("aria-current", "true");
    button.append(node("strong", item.label), node("small", item.id));
    button.addEventListener("click", () => openAsset(item));
    const row = node("li");
    row.append(button);
    list.append(row);
  }
}

function renderQueue() {
  const filter = byId("filter").value.trim().toLowerCase();
  const keep = item => !filter || `${item.label} ${item.id}`.toLowerCase().includes(filter);
  text("queue-count", queue.pending.length);
  listItems("queue", queue.pending.filter(keep));
  listItems("disputes", queue.disputes.filter(keep));
  show("dispute-area", queue.arbitrator && queue.disputes.length > 0);
  if (!queue.pending.length) byId("queue").append(node("li", "暂无待审条目", "muted"));
}

function selectForm() {
  const decision = byId("decision").value;
  show("patch-label", decision === "modified");
  byId("patch").required = decision === "modified";
  byId("comment").required = decision === "rejected";
}

function clearCard() {
  selection += 1;
  pageRequest += 1;
  active = null;
  openedAt = null;
  if (imageUrl) URL.revokeObjectURL(imageUrl);
  imageUrl = null;
  show("document", false);
  show("review", false);
  show("empty", true);
  byId("page-image").removeAttribute("src");
}

async function refresh() {
  queue = await api("/api/assets");
  text("pack", queue.pack);
  text("description", queue.description);
  text("session", queue.reviewer_id || "只读预览");
  show("logout", Boolean(queue.reviewer_id));
  show("workspace", true);
  show("login", false);
  renderQueue();
}

function endpoint(card) {
  return `/api/assets/${encodeURIComponent(card.type)}/${encodeURIComponent(card.id)}`;
}

function factList(container, items) {
  const target = byId(container);
  const list = node("dl");
  for (const [label, values] of items) {
    if (!values?.length) continue;
    list.append(node("dt", label));
    for (const value of values) list.append(node("dd", value));
  }
  target.replaceChildren(list);
}

function renderEntry(asset) {
  const logic = asset.structured_logic;
  factList("logic", [
    ["适用人群", [asset.applicability.target_population]],
    ["条件", logic.conditions.map(item => [item.metric, item.operator, item.value, item.unit].filter(v => v !== null).join(" "))],
    ["推荐动作", logic.recommended_actions.map(item => item.action_text)],
    ["禁忌", logic.contraindications.map(item => item.item_name + " · " + item.reason)],
  ]);
  text("clinician-text", asset.dual_expression.clinician_layer);
  const patient = asset.dual_expression.patient_layer;
  factList("patient-text", [
    ["摘要", [patient.summary]], ["行动建议", [patient.action_guide]],
    ["危险提示", patient.red_flag_prompts], ["禁止行为", patient.prohibited_actions],
  ]);
}

let mermaidModule;

function loadMermaid() {
  if (!mermaidModule) {
    mermaidModule = new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = "/vendor/mermaid.js";
      script.addEventListener("load", () => {
        window.mermaid.initialize({ startOnLoad: false, securityLevel: "strict", flowchart: { htmlLabels: false } });
        resolve(window.mermaid);
      });
      script.addEventListener("error", reject);
      document.head.append(script);
    });
  }
  return mermaidModule;
}

function renderPathway(asset) {
  const target = byId("pathway-graph");
  const labels = new Map(asset.nodes.map((item, index) => [item.node_id, [item, "n" + index]]));
  const layers = [[asset.start_node_id]];
  const seen = new Set([asset.start_node_id]);
  for (let i = 0; i < layers.length; i += 1) {
    const following = asset.transitions.filter(edge => layers[i].includes(edge.from_node_id))
      .map(edge => edge.to_node_id).filter(id => !seen.has(id));
    const unique = [...new Set(following)];
    if (unique.length) {
      layers.push(unique);
      unique.forEach(id => seen.add(id));
    }
  }
  const detached = [...labels.keys()].filter(id => !seen.has(id));
  if (detached.length) layers.push(detached);
  target.replaceChildren();
  for (const layer of layers) {
    const line = node("div", undefined, "path-layer");
    for (const id of layer) {
      const [item] = labels.get(id) ?? [{ title: id, node_type: "missing" }];
      const block = node("div", item.title, "path-node");
      block.dataset.kind = item.node_type;
      line.append(block);
    }
    target.append(line);
  }
  for (const edge of asset.transitions) {
    const left = labels.get(edge.from_node_id)?.[0].title || edge.from_node_id;
    const right = labels.get(edge.to_node_id)?.[0].title || edge.to_node_id;
    const row = node("div", `${left} → ${right} · 优先级 ${edge.priority}`, "path-edge");
    row.append(node("code", " " + (edge.condition_logic ? JSON.stringify(edge.condition_logic) : "默认")));
    target.append(row);
  }
  const safeLabel = value => value.replace(/[\r\n"<>&`]/g, " ");
  const mermaid = ["flowchart TD", ...[...labels.values()].map(([item, id]) => `  ${id}["${safeLabel(item.title)}"]`)];
  for (const edge of asset.transitions) {
    const left = labels.get(edge.from_node_id)?.[1];
    const right = labels.get(edge.to_node_id)?.[1];
    if (left && right) mermaid.push(`  ${left} -->|优先级 ${edge.priority}| ${right}`);
  }
  const source = mermaid.join("\n");
  const diagram = node("div");
  target.prepend(diagram);
  text("mermaid-source", source);
  const diagramId = "review-pathway-" + selection;
  loadMermaid().then(renderer => renderer.render(diagramId, source)).then(({ svg }) => {
    if (diagram.isConnected) {
      diagram.innerHTML = svg;
      target.querySelectorAll(".path-layer").forEach(layer => layer.remove());
    }
  }).catch(() => {});
}

function selectSource(index) {
  sourceIndex = index;
  const source = active.sources[index];
  text("excerpt", source?.anchor.verbatim_quote);
  text("anchor-location", source
    ? [source.anchor.page ? `第 ${source.anchor.page} 页` : "", source.anchor.section_path].filter(Boolean).join(" · ")
    : "");
  show("excerpt-area", Boolean(source));
  if (!source?.preview_available) {
    pageRequest += 1;
    text("page-status", source ? "该锚点暂无本地 PDF 或图片，可以核对下方摘录。" : "该路径没有已登记的来源锚点。");
    text("highlight-state", "");
    show("page-image", false);
    show("page-nav", false);
    return;
  }
  loadPage(source.anchor.page || 1);
}

async function loadPage(page) {
  const current = active;
  const request = ++pageRequest;
  text("page-status", "正在载入原文");
  show("page-image", false);
  try {
    const response = await api(`${endpoint(current)}/page/${sourceIndex}?page=${page}`, {}, true);
    const blob = await response.blob();
    if (request !== pageRequest) return;
    if (imageUrl) URL.revokeObjectURL(imageUrl);
    imageUrl = URL.createObjectURL(blob);
    pageNumber = Number(response.headers.get("X-Page"));
    pageCount = Number(response.headers.get("X-Page-Count"));
    byId("page-image").src = imageUrl;
    text("page-count", `${pageNumber} / ${pageCount}`);
    text("highlight-state", Number(response.headers.get("X-Highlights")) > 0 ? "已定位原文" : "");
    byId("previous-page").disabled = pageNumber <= 1;
    byId("next-page").disabled = pageNumber >= pageCount;
    show("page-image", true);
    show("page-nav", true);
    text("page-status", "");
  } catch (error) {
    if (request === pageRequest) text("page-status", error.message);
  }
}

async function openAsset(item) {
  notice("");
  clearCard();
  const request = selection;
  try {
    const card = await api(endpoint(item));
    if (request !== selection) return;
    active = card;
    const isPathway = card.type === "pathway";
    text("asset-id", card.id);
    text("asset-type", isPathway ? "处置路径 · 双人审核" : "知识条目");
    text("asset-title", isPathway ? card.content.title : card.content.clinical_topic.replaceAll("_", " "));
    show("entry-content", !isPathway);
    show("pathway-content", isPathway);
    if (isPathway) renderPathway(card.content); else renderEntry(card.content);
    byId("source-select").replaceChildren(...card.sources.map((source, index) => {
      const option = node("option", [source.title, source.anchor.page ? `第 ${source.anchor.page} 页` : ""]
        .filter(Boolean).join(" · "));
      option.value = index;
      return option;
    }));
    show("source-select", card.sources.length > 0);
    show("review-form", Boolean(card.ticket));
    show("readonly", !card.ticket && !card.arbitration && !queue.reviewer_id);
    show("arbitration-form", Boolean(card.arbitration));
    byId("review-form").reset();
    byId("arbitration-form").reset();
    if (card.arbitration) {
      byId("rejection-history").replaceChildren(
        ...card.arbitration.reasons.map(reason => node("p", reason)),
        ...card.arbitration.records.map(item => node("p", `${item.decision === "reopen_review" ? "重新送审" : "维持驳回"} · ${item.reason}`)),
      );
    }
    openedAt = card.ticket ? Date.now() : null;
    text("timer", "00:00");
    selectForm();
    selectSource(0);
    show("document", true);
    show("review", true);
    show("empty", false);
    renderQueue();
  } catch (error) {
    if (request === selection) notice(error.message, true);
  }
}

async function submitForm(form, action, payload, success) {
  const button = form.querySelector('button[type="submit"]');
  button.disabled = true;
  try {
    await api(`${endpoint(active)}/${action}`, { method: "POST", body: JSON.stringify(payload) });
    clearCard();
    await refresh();
    notice(success);
  } catch (error) {
    notice(error.message, true);
  } finally {
    button.disabled = false;
  }
}

byId("filter").addEventListener("input", renderQueue);
byId("login-form").addEventListener("submit", async event => {
  event.preventDefault();
  token = byId("token").value;
  try {
    await refresh();
    byId("token").value = "";
    text("login-error", "");
  } catch (error) {
    token = "";
    text("login-error", error.message);
  }
});
byId("logout").addEventListener("click", () => {
  token = "";
  clearCard();
  show("workspace", false);
  show("login", true);
});
byId("source-select").addEventListener("change", event => selectSource(Number(event.target.value)));
byId("previous-page").addEventListener("click", () => loadPage(pageNumber - 1));
byId("next-page").addEventListener("click", () => loadPage(pageNumber + 1));
byId("anchor-page").addEventListener("click", () => loadPage(active.sources[sourceIndex].anchor.page || 1));
byId("decision").addEventListener("change", selectForm);
byId("review-form").addEventListener("submit", event => {
  event.preventDefault();
  const decision = byId("decision").value;
  let modified = null;
  if (decision === "modified") {
    try {
      modified = JSON.parse(byId("patch").value);
      if (!modified || typeof modified !== "object" || Array.isArray(modified)) throw new Error();
    } catch {
      notice("修改内容必须是 JSON 对象。", true);
      return;
    }
  }
  submitForm(event.currentTarget, "review", {
    ticket: active.ticket, decision, modified_content: modified, comment: byId("comment").value,
  }, "审核已写入知识包并通过严格校验。");
});
byId("arbitration-form").addEventListener("submit", event => {
  event.preventDefault();
  submitForm(event.currentTarget, "arbitration", {
    revision: active.revision, review_count: active.arbitration.review_count,
    decision: byId("disposition").value, reason: byId("reason").value,
  }, "仲裁记录已写入。");
});
setInterval(() => {
  if (openedAt === null) return;
  const seconds = Math.max(0, Math.floor((Date.now() - openedAt) / 1000));
  const minutes = String(Math.floor(seconds / 60)).padStart(2, "0");
  text("timer", minutes + ":" + String(seconds % 60).padStart(2, "0"));
}, 1000);

api("/api/config").then(config => {
  if (config.authentication_required) {
    text("session", "需要专家令牌");
    show("login", true);
    return;
  }
  return refresh();
}).catch(error => {
  text("session", "审核台不可用");
  text("login-error", error.message);
  show("login", true);
});
