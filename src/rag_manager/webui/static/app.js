(function () {
  "use strict";

  const uiToken = document.querySelector('meta[name="rag-ui-token"]')?.content || "";
  const state = {
    offset: 0,
    limit: 60,
    totalMatched: 0,
    books: [],
    selected: new Set(),
    eventSource: null,
    lastHistorySig: null,
  };

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function showToast(msg) {
    const region = document.getElementById("toast-region");
    const box = el("div", "toast", msg);
    region.appendChild(box);
    setTimeout(() => box.remove(), 4500);
  }

  async function apiFetch(url, options = {}) {
    const headers = Object.assign(
      { Authorization: `Bearer ${uiToken}` },
      options.headers || {}
    );
    const resp = await fetch(url, Object.assign({}, options, { headers }));
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      throw new Error(data.detail || data.error || `HTTP ${resp.status}`);
    }
    return data;
  }

  function applyTheme(theme) {
    const normalized = theme === "dark" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", normalized);
    document.documentElement.style.colorScheme = normalized;
    const schemeMeta = document.querySelector('meta[name="color-scheme"]');
    if (schemeMeta) {
      schemeMeta.setAttribute("content", normalized);
    }
    localStorage.setItem("rag_theme", normalized);
    document.getElementById("theme-toggle").textContent =
      normalized === "dark" ? "Light Mode" : "Dark Mode";
  }

  function initTheme() {
    const saved = localStorage.getItem("rag_theme");
    const preferred =
      saved || (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    applyTheme(preferred);
    document.getElementById("theme-toggle").addEventListener("click", () => {
      const curr = document.documentElement.getAttribute("data-theme");
      applyTheme(curr === "dark" ? "light" : "dark");
    });
  }

  function initTabs() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.getAttribute("data-tab");
        document.querySelectorAll(".tab-btn").forEach((b) => {
          const active = b === btn;
          b.classList.toggle("active", active);
          b.setAttribute("aria-selected", active ? "true" : "false");
        });
        document.querySelectorAll(".tab-panel").forEach((panel) => {
          const active = panel.id === `tab-${target}`;
          panel.classList.toggle("active", active);
          panel.hidden = !active;
        });
      });
    });
  }

  function formatBytes(bytes) {
    if (!bytes) return "0 MB";
    const mb = bytes / (1024 * 1024);
    if (mb < 1024) return `${mb.toFixed(1)} MB`;
    return `${(mb / 1024).toFixed(2)} GB`;
  }

  async function refreshHealth() {
    try {
      const h = await fetch("/health").then((r) => r.json());
      const pill = document.getElementById("ollama-pill");
      const text = document.getElementById("ollama-pill-text");
      if (h.ok) {
        pill.className = "pill pill-ok";
        text.textContent = `Ollama: ${h.ollama.primary_model} ready`;
      } else {
        pill.className = "pill pill-err";
        text.textContent = "Ollama offline (:11434)";
      }

      const db = h.database || {};
      document.getElementById("kpi-db-size").textContent = formatBytes(h.db_size_bytes || 0);
      const imgs = (db.modalities && db.modalities.page_image) || 0;
      document.getElementById("kpi-chunks-sub").textContent =
        `${db.chunks || 0} chunks (${imgs} PNG pages)`;

      const pp = h.power_plan || {};
      const sel = document.getElementById("power-plan-select");
      if (pp.preset) {
        sel.value = pp.preset;
      }
      sel.disabled = !pp.supported;
    } catch (err) {
      showToast(`Health check failed: ${err.message}`);
    }
  }

  async function refreshCatalog() {
    const q = document.getElementById("filter-q").value.trim();
    const cluster = document.getElementById("filter-cluster")?.value || "";
    const domain = document.getElementById("filter-domain").value;
    const fmt = document.getElementById("filter-format").value;
    const status = document.getElementById("filter-status").value;
    const params = new URLSearchParams({
      q,
      cluster,
      domain,
      format: fmt,
      status,
      limit: String(state.limit),
      offset: String(state.offset),
    });

    const data = await apiFetch(`/v1/catalog?${params.toString()}`);
    const summary = data.summary || {};
    document.getElementById("kpi-total-books").textContent = String(summary.total_books || 0);
    document.getElementById("kpi-embedded").textContent = String(
      (summary.embedded || 0) + (summary.modified || 0)
    );
    document.getElementById("kpi-unembedded").textContent = String(summary.not_embedded || 0);

    const domSel = document.getElementById("filter-domain");
    if (domSel.options.length <= 1 && Array.isArray(data.domains)) {
      data.domains.forEach((d) => {
        const opt = document.createElement("option");
        opt.value = d.domain;
        opt.textContent = `${d.domain} (${d.embedded}/${d.total})`;
        domSel.appendChild(opt);
      });
    }

    state.books = data.books || [];
    state.totalMatched = data.total_matched || 0;
    renderCatalogRows();
  }

  function statusBadge(book) {
    if (book.embed_status === "embedded") {
      return el("span", "badge badge-embedded", `Embedded (${book.chunk_count})`);
    }
    if (book.embed_status === "modified") {
      return el("span", "badge badge-modified", "Modified");
    }
    return el("span", "badge badge-unembedded", "Not Embedded");
  }

  function updateSelectionButton() {
    const btn = document.getElementById("btn-queue-selected");
    btn.textContent = `Queue Selected (${state.selected.size})`;
    btn.disabled = state.selected.size === 0;
  }

  function renderCatalogRows() {
    const tbody = document.getElementById("catalog-tbody");
    tbody.innerHTML = "";
    if (!state.books.length) {
      const tr = el("tr");
      const td = el("td", "empty-cell", "No books match the current filters.");
      td.colSpan = 7;
      tr.appendChild(td);
      tbody.appendChild(tr);
    } else {
      state.books.forEach((book) => {
        const tr = el("tr");

        const tdChk = el("td");
        const chk = document.createElement("input");
        chk.type = "checkbox";
        chk.checked = state.selected.has(book.file_path);
        chk.setAttribute("aria-label", `Select ${book.title}`);
        chk.addEventListener("change", () => {
          if (chk.checked) state.selected.add(book.file_path);
          else state.selected.delete(book.file_path);
          updateSelectionButton();
        });
        tdChk.appendChild(chk);

        const tdCov = el("td");
        const covWrap = el("div", "book-cover-wrap");
        const covImg = document.createElement("img");
        covImg.className = "book-cover-img";
        covImg.loading = "lazy";
        covImg.decoding = "async";
        covImg.alt = "";
        covImg.src = `/v1/assets/book-cover?path=${encodeURIComponent(book.file_path)}&token=${encodeURIComponent(uiToken)}`;
        covImg.addEventListener("error", () => {
          covWrap.textContent = book.format || "BOOK";
        });
        covWrap.appendChild(covImg);
        tdCov.appendChild(covWrap);

        const tdTitle = el("td");
        tdTitle.appendChild(el("div", "book-title", book.title));
        tdTitle.appendChild(el("div", "book-author", book.author));

        const tdDomain = el("td");
        tdDomain.appendChild(el("div", "", `${book.domain}${book.cluster ? ` · [${book.cluster}]` : ""}`));
        if (book.subfolder && book.subfolder !== ".") {
          tdDomain.appendChild(el("div", "book-author", book.subfolder));
        }

        const tdFmt = el("td", "", `${book.format} · ${book.size_str}`);
        const tdStatus = el("td");
        tdStatus.appendChild(statusBadge(book));

        const tdAct = el("td");
        const actWrap = el("div", "row-actions");
        const btnEmbed = el(
          "button",
          "btn btn-secondary btn-sm",
          book.embed_status === "embedded" ? "Re-Embed" : "Embed"
        );
        btnEmbed.type = "button";
        btnEmbed.addEventListener("click", () =>
          enqueuePaths([book.file_path], book.embed_status === "embedded")
        );
        actWrap.appendChild(btnEmbed);

        if (book.xref_id) {
          const btnObs = el("button", "btn btn-ghost btn-sm", "Obsidian Hub");
          btnObs.type = "button";
          btnObs.addEventListener("click", () => exportObsidianHub(book.xref_id));
          actWrap.appendChild(btnObs);
        }
        tdAct.appendChild(actWrap);

        tr.append(tdChk, tdCov, tdTitle, tdDomain, tdFmt, tdStatus, tdAct);
        tbody.appendChild(tr);
      });
    }

    const startIdx = state.totalMatched === 0 ? 0 : state.offset + 1;
    const endIdx = Math.min(state.offset + state.limit, state.totalMatched);
    document.getElementById("catalog-count").textContent =
      `Showing ${startIdx}–${endIdx} of ${state.totalMatched} matching books`;
    document.getElementById("btn-prev").disabled = state.offset === 0;
    document.getElementById("btn-next").disabled = state.offset + state.limit >= state.totalMatched;
    updateSelectionButton();
  }

  async function enqueuePaths(filePaths, force = false) {
    const profile = document.getElementById("ingest-profile").value;
    const renderImages = document.getElementById("ingest-images").value;
    const maxPages = Number(document.getElementById("ingest-max-pages").value || 0);
    try {
      const res = await apiFetch("/v1/jobs/enqueue", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          file_paths: filePaths,
          profile,
          render_images: renderImages,
          max_image_pages: maxPages,
          force,
        }),
      });
      showToast(`Queued ${res.enqueued.length} book(s) on "${profile}" profile.`);
      state.selected.clear();
      document.getElementById("chk-all").checked = false;
      renderQueueState(res);
      renderCatalogRows();
      connectJobStream();
    } catch (err) {
      showToast(`Queue failed: ${err.message}`);
    }
  }

  async function exportObsidianHub(xrefId) {
    try {
      const res = await apiFetch(`/v1/xref/${encodeURIComponent(xrefId)}/export-note`, {
        method: "POST",
      });
      showToast(`Created Obsidian hub: ${res.note_path}`);
    } catch (err) {
      showToast(`Export note: ${err.message}`);
    }
  }

  function renderQueueState(data) {
    const active = data.active;
    const queued = data.queued || [];
    const history = data.history || [];

    const activeBox = document.getElementById("active-job-box");
    const btnPause = document.getElementById("btn-pause");
    const btnResume = document.getElementById("btn-resume");
    const btnCancel = document.getElementById("btn-cancel");
    const btnClear = document.getElementById("btn-clear-queue");

    if (active) {
      activeBox.hidden = false;
      document.getElementById("active-job-title").textContent =
        `${active.title} (${active.profile})`;
      document.getElementById("active-job-badge").textContent = active.status;
      const pct = active.total_chunks
        ? Math.min(100, Math.round((active.current_chunk / active.total_chunks) * 100))
        : 0;
      const eta = active.eta_seconds !== null ? ` · ETA ${Math.round(active.eta_seconds)}s` : "";
      document.getElementById("active-job-stats").textContent =
        `${active.current_chunk} / ${active.total_chunks} chunks (${pct}%)${eta}`;
      document.getElementById("active-job-fill").style.width = `${pct}%`;
      document.getElementById("queue-summary").textContent =
        `${active.status.toUpperCase()} · ${queued.length} queued`;
    } else {
      activeBox.hidden = true;
      document.getElementById("queue-summary").textContent =
        queued.length > 0
          ? `${queued.length} book(s) queued`
          : "Idle — select books below and click Queue Selected.";
    }

    btnPause.disabled = !active || data.paused;
    btnPause.hidden = Boolean(data.paused);
    btnResume.disabled = !data.paused;
    btnResume.hidden = !data.paused;
    btnCancel.disabled = !active;
    btnClear.disabled = queued.length === 0;

    const list = document.getElementById("queue-list");
    list.innerHTML = "";
    queued.forEach((j) => {
      const row = el("div", "queue-item");
      row.appendChild(el("span", "", `Queued: ${j.title} (${j.profile})`));
      row.appendChild(el("span", "badge badge-info", "queued"));
      list.appendChild(row);
    });
    history.forEach((j) => {
      const row = el("div", "queue-item");
      const msg =
        j.status === "completed" && j.result
          ? `${j.result.status} · ${j.result.total_chunks} chunks in ${j.elapsed_seconds}s`
          : j.error || j.status;
      row.appendChild(el("span", "", `${j.title}: ${msg}`));
      const badgeCls = j.status === "completed" ? "badge badge-embedded" : "badge badge-modified";
      row.appendChild(el("span", badgeCls, j.status));
      list.appendChild(row);
    });

    const historySig = history.map((j) => `${j.job_id}:${j.status}`).join("|");
    if (state.lastHistorySig !== null && historySig !== state.lastHistorySig) {
      refreshCatalog();
      refreshHealth();
    }
    state.lastHistorySig = historySig;
  }

  function disconnectJobStream() {
    if (state.eventSource) {
      state.eventSource.close();
      state.eventSource = null;
    }
  }

  function connectJobStream() {
    if (document.hidden || state.eventSource) {
      return;
    }
    const url = `/v1/jobs/stream?token=${encodeURIComponent(uiToken)}`;
    const es = new EventSource(url);
    es.onmessage = (evt) => {
      try {
        const data = JSON.parse(evt.data);
        renderQueueState(data);
      } catch {
        // Ignore malformed SSE payloads
      }
    };
    es.onerror = () => {
      // Browser auto-reconnects if tab stays open; close cleanly when hidden
      if (document.hidden) {
        disconnectJobStream();
      }
    };
    state.eventSource = es;
  }

  async function runSearch(evt) {
    evt.preventDefault();
    const query = document.getElementById("search-input").value.trim();
    if (!query) return;
    const cluster = document.getElementById("search-cluster")?.value || null;
    const domain = document.getElementById("search-domain")?.value.trim() || null;
    const modality = document.getElementById("search-modality").value || null;
    const title = document.getElementById("search-title").value.trim() || null;
    const ftsOnly = document.getElementById("search-fts").checked;

    const meta = document.getElementById("search-meta");
    const box = document.getElementById("search-results");
    meta.textContent = "Searching…";
    box.innerHTML = "";
    try {
      const res = await apiFetch("/v1/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query,
          top_k: 8,
          cluster,
          domain,
          modality,
          title,
          fts_only: ftsOnly,
        }),
      });
      meta.textContent = `${res.count} hit(s) via ${res.mode} (cluster: ${res.cluster || "all"})`;
      if (!res.hits.length) {
        box.appendChild(el("p", "muted", "No matching chunks found."));
        return;
      }
      res.hits.forEach((hit) => {
        const card = el("article", "hit-card");
        const body = el("div", "hit-body");
        const head = el("div", "hit-head");
        head.appendChild(el("strong", "", hit.title));
        if (hit.cluster) {
          head.appendChild(el("span", "badge badge-unembedded", hit.domain ? `${hit.cluster}:${hit.domain}` : hit.cluster));
        }
        if (hit.page_number !== null) {
          head.appendChild(el("span", "badge badge-info", `p.${hit.page_number}`));
        }
        head.appendChild(el("span", "badge badge-unembedded", hit.modality));
        if (hit.cosine_similarity !== null) {
          head.appendChild(
            el("span", "badge badge-embedded", `cos ${hit.cosine_similarity.toFixed(3)}`)
          );
        }
        body.appendChild(head);
        body.appendChild(el("div", "hit-snippet", hit.text_content.slice(0, 520)));

        const actions = el("div", "row-actions");
        const expBtn = el("button", "btn btn-ghost btn-sm", "Export Reading Hub");
        expBtn.type = "button";
        expBtn.addEventListener("click", () => exportObsidianHub(hit.xref_id));
        actions.appendChild(expBtn);
        body.appendChild(actions);

        card.appendChild(body);
        if (hit.modality === "page_image") {
          const imgUrl = `/v1/assets/page-image/${encodeURIComponent(hit.chunk_id)}?token=${encodeURIComponent(uiToken)}`;
          const img = document.createElement("img");
          img.src = imgUrl;
          img.alt = `${hit.title} page ${hit.page_number || ""}`;
          img.className = "hit-thumb";
          img.addEventListener("click", () => openModal(imgUrl, `${hit.title} — Page ${hit.page_number || ""}`));
          card.appendChild(img);
        }
        box.appendChild(card);
      });
    } catch (err) {
      meta.textContent = "";
      showToast(`Search failed: ${err.message}`);
    }
  }

  function openModal(url, title) {
    document.getElementById("modal-title").textContent = title;
    document.getElementById("modal-img").src = url;
    document.getElementById("image-modal").hidden = false;
  }

  function closeModal() {
    document.getElementById("image-modal").hidden = true;
    document.getElementById("modal-img").removeAttribute("src");
  }

  function wireEvents() {
    let filterTimer = null;
    const resetAndLoad = () => {
      state.offset = 0;
      refreshCatalog();
    };
    document.getElementById("filter-q").addEventListener("input", () => {
      clearTimeout(filterTimer);
      filterTimer = setTimeout(resetAndLoad, 200);
    });
    ["filter-cluster", "filter-domain", "filter-format", "filter-status"].forEach((id) => {
      document.getElementById(id)?.addEventListener("change", resetAndLoad);
    });

    document.getElementById("btn-prev").addEventListener("click", () => {
      state.offset = Math.max(0, state.offset - state.limit);
      refreshCatalog();
    });
    document.getElementById("btn-next").addEventListener("click", () => {
      state.offset += state.limit;
      refreshCatalog();
    });

    const toggleVisible = (checked) => {
      state.books.forEach((b) => {
        if (checked) state.selected.add(b.file_path);
        else state.selected.delete(b.file_path);
      });
      renderCatalogRows();
    };
    document.getElementById("chk-all").addEventListener("change", (e) => {
      toggleVisible(e.target.checked);
    });
    document.getElementById("btn-select-page").addEventListener("click", () => {
      document.getElementById("chk-all").checked = true;
      toggleVisible(true);
    });
    document.getElementById("btn-clear-sel").addEventListener("click", () => {
      state.selected.clear();
      document.getElementById("chk-all").checked = false;
      renderCatalogRows();
    });
    document.getElementById("btn-queue-selected").addEventListener("click", () => {
      enqueuePaths(Array.from(state.selected), false);
    });

    document.getElementById("btn-pause").addEventListener("click", async () => {
      renderQueueState(await apiFetch("/v1/jobs/pause", { method: "POST" }));
    });
    document.getElementById("btn-resume").addEventListener("click", async () => {
      renderQueueState(await apiFetch("/v1/jobs/resume", { method: "POST" }));
    });
    document.getElementById("btn-cancel").addEventListener("click", async () => {
      renderQueueState(await apiFetch("/v1/jobs/cancel", { method: "POST" }));
    });
    document.getElementById("btn-clear-queue").addEventListener("click", async () => {
      renderQueueState(await apiFetch("/v1/jobs/clear", { method: "POST" }));
    });

    document.getElementById("power-plan-select").addEventListener("change", async (e) => {
      const preset = e.target.value;
      if (!preset) return;
      try {
        const res = await apiFetch("/v1/system/power-plan", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ preset }),
        });
        showToast(`Active Windows Power Plan: ${res.active_name}`);
        if (preset === "cool" || preset === "balanced") {
          document.getElementById("ingest-profile").value = preset;
        }
      } catch (err) {
        showToast(`Power switch failed: ${err.message}`);
      }
    });

    document.getElementById("search-form").addEventListener("submit", runSearch);
    document.getElementById("modal-close").addEventListener("click", closeModal);
    document.querySelector(".modal-backdrop").addEventListener("click", closeModal);
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") closeModal();
    });
  }

  async function boot() {
    initTheme();
    initTabs();
    wireEvents();
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) {
        disconnectJobStream();
      } else {
        refreshHealth();
        refreshCatalog();
        connectJobStream();
      }
    });
    const jobsPromise = apiFetch("/v1/jobs").then(renderQueueState).catch(() => {});
    await Promise.all([refreshHealth(), refreshCatalog(), jobsPromise]);
    connectJobStream();
  }

  boot();
})();


// ---- Summary-First KG Pipeline Tab -----------------------------------------
(function initKgPipelineTab() {
  const tabBtn = document.getElementById("tab-btn-kg");
  if (!tabBtn) return;

  const statusLine = document.getElementById("kg-status-line");
  const covLine = document.getElementById("kg-coverage-line");
  const proxyPill = document.getElementById("kg-proxy-pill");
  const smPill = document.getElementById("kg-sm-pill");
  const raptorSel = document.getElementById("kg-raptor-model");
  const ontoSel = document.getElementById("kg-ontology-model");
  const raptorRouteSel = document.getElementById("kg-raptor-route");
  const ontoRouteSel = document.getElementById("kg-ontology-route");
  const raptorEffSel = document.getElementById("kg-raptor-effort");
  const ontoEffSel = document.getElementById("kg-ontology-effort");
  const bookSel = document.getElementById("kg-book-select");
  const harnessInput = document.getElementById("kg-harness-cmd");
  const sectionsBox = document.getElementById("kg-sections-box");
  const promptPreview = document.getElementById("kg-prompt-preview");
  const titleInput = document.getElementById("kg-title-filter");
  const limitInput = document.getElementById("kg-limit-input");
  const progFill = document.getElementById("kg-progress-fill");
  const approveBtn = document.getElementById("kg-btn-approve");
  const verifyOut = document.getElementById("kg-verify-output");
  let kgPollTimer = null;

  function selectedSections() {
    if (!sectionsBox) return { titles: null, ids: null };
    const checked = Array.from(sectionsBox.querySelectorAll("input[type=checkbox]:checked"));
    if (!checked.length) return { titles: null, ids: null };
    return {
      titles: checked.map((el) => el.getAttribute("data-title")).filter(Boolean),
      ids: checked.map((el) => el.getAttribute("data-sumid")).filter(Boolean),
    };
  }

  async function loadKgBooks() {
    if (!bookSel) return;
    try {
      const data = await apiFetch("/v1/kg/books");
      const prev = bookSel.value;
      bookSel.innerHTML = "<option value=\"\">All Embedded Books (or pick one…)</option>";
      (data.books || []).forEach((b) => {
        const opt = document.createElement("option");
        opt.value = b.artifact_id;
        opt.textContent = `${b.title} (R:${b.raptor_nodes} / O:${b.ontology_done})`;
        if (b.artifact_id === prev) opt.selected = true;
        bookSel.appendChild(opt);
      });
    } catch (_err) {
      // non-fatal
    }
  }

  async function loadKgSections(artifactId) {
    if (!sectionsBox) return;
    if (!artifactId) {
      sectionsBox.hidden = true;
      sectionsBox.innerHTML = "";
      return;
    }
    const data = await apiFetch(`/v1/kg/sections?artifact_id=${encodeURIComponent(artifactId)}`);
    const secs = data.sections || [];
    sectionsBox.innerHTML = "";
    secs.forEach((s) => {
      const lbl = document.createElement("label");
      lbl.className = "chk-inline";
      lbl.style.marginRight = "12px";
      const badge = s.ontologized ? " [L3+L4]" : s.summarized ? " [L3]" : "";
      lbl.innerHTML = `<input type="checkbox" data-title="${s.section_title.replace(/"/g, "&quot;")}" data-sumid="${s.summary_id}" /> <span>${s.section_title} (${s.chunks} ch)${badge}</span>`;
      sectionsBox.appendChild(lbl);
    });
    sectionsBox.hidden = secs.length === 0;
  }

  function fillModelSelect(sel, models, current) {
    if (!sel || !Array.isArray(models) || !models.length) return;
    const prev = sel.value || current || models[0];
    sel.innerHTML = "";
    models.forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m;
      opt.textContent = m;
      if (m === prev) opt.selected = true;
      sel.appendChild(opt);
    });
  }

  async function refreshKg(includeProbes = true) {
    try {
      const data = await apiFetch(`/v1/kg/status?include_probes=${includeProbes ? "true" : "false"}`);
      const pct = data.total > 0 ? Math.min(100, Math.round((100 * data.done) / data.total)) : 0;
      if (progFill) progFill.style.width = `${pct}%`;
      if (statusLine) {
        statusLine.textContent = `State: ${data.state} | Stage: ${data.stage} | ${data.done}/${data.total} ${data.current_item || ""}` + (data.error ? ` | Error: ${data.error}` : "");
      }
      if (covLine && data.coverage) {
        const c = data.coverage;
        covLine.textContent = `Books w/ RAPTOR: ${c.books_with_raptor}/${c.books_total} · L0: ${c.summary_nodes_l0} · L1: ${c.summary_nodes_l1} · Concepts: ${c.concepts} · Edges: ${c.concept_edges} · Ontology Summaries Done: ${c.ontology_summaries_done}`;
      }
      if (approveBtn) approveBtn.disabled = data.state !== "awaiting_verify";
      if (data.cli_proxy) {
        if (proxyPill) proxyPill.textContent = data.cli_proxy.reachable ? `CLIProxyAPI: ${data.cli_proxy.models.length} models` : "CLIProxyAPI: offline";
        fillModelSelect(raptorSel, data.cli_proxy.models, data.raptor_model);
        fillModelSelect(ontoSel, data.cli_proxy.models, data.ontology_model);
      }
      if (data.server_manager && smPill) {
        smPill.textContent = data.server_manager.reachable ? "Server Manager: online" : "Server Manager: offline";
      }
      if (data.state === "running" && !kgPollTimer) {
        kgPollTimer = window.setInterval(() => refreshKg(false), 2000);
      } else if (data.state !== "running" && kgPollTimer) {
        window.clearInterval(kgPollTimer);
        kgPollTimer = null;
      }
    } catch (err) {
      if (statusLine) statusLine.textContent = `KG status error: ${err.message}`;
    }
  }

  async function startStage(stage) {
    const picked = selectedSections();
    const body = {
      stage,
      artifact_id: bookSel && bookSel.value ? bookSel.value : null,
      section_titles: picked.titles,
      summary_ids: picked.ids,
      title: titleInput && titleInput.value.trim() ? titleInput.value.trim() : null,
      limit: limitInput && Number(limitInput.value) > 0 ? Number(limitInput.value) : null,
      raptor_model: raptorSel ? raptorSel.value : null,
      ontology_model: ontoSel ? ontoSel.value : null,
      raptor_effort: raptorEffSel ? raptorEffSel.value : null,
      ontology_effort: ontoEffSel ? ontoEffSel.value : null,
      raptor_route: raptorRouteSel ? raptorRouteSel.value : null,
      ontology_route: ontoRouteSel ? ontoRouteSel.value : null,
      harness_cmd: harnessInput && harnessInput.value.trim() ? harnessInput.value.trim() : null,
      auto_pause_for_verify: stage === "auto",
    };
    await apiFetch("/v1/kg/start", { method: "POST", body: JSON.stringify(body) });
    refreshKg(false);
  }

  async function copyPrompt(stage) {
    const aid = bookSel ? bookSel.value : "";
    if (!aid) {
      if (statusLine) statusLine.textContent = "Select a book first to generate a Copy Prompt.";
      return;
    }
    const picked = selectedSections();
    const data = await apiFetch("/v1/kg/prompt", {
      method: "POST",
      body: JSON.stringify({
        stage,
        artifact_id: aid,
        section_titles: picked.titles,
        summary_ids: picked.ids,
      }),
    });
    if (promptPreview) {
      promptPreview.value = data.prompt || "";
      promptPreview.hidden = false;
    }
    if (navigator.clipboard && data.prompt) {
      try {
        await navigator.clipboard.writeText(data.prompt);
      } catch (_err) {
        // preview textarea still populated
      }
    }
    if (statusLine) statusLine.textContent = `Copied ${stage} prompt (${(data.items || []).length} items) to clipboard!`;
  }

  async function verifyStage(stage) {
    if (!verifyOut) return;
    verifyOut.innerHTML = "<p class=\"muted\">Sampling…</p>";
    const data = await apiFetch(`/v1/kg/verify?stage=${encodeURIComponent(stage)}&sample_size=5`);
    const items = data.samples || [];
    if (!items.length) {
      verifyOut.innerHTML = `<p class="muted">No ${stage} items found yet.</p>`;
      return;
    }
    const pre = document.createElement("pre");
    pre.textContent = JSON.stringify({ health: data.health, samples: items }, null, 2);
    verifyOut.innerHTML = "";
    verifyOut.appendChild(pre);
  }

  tabBtn.addEventListener("click", () => {
    refreshKg(true);
    loadKgBooks();
  });
  bookSel?.addEventListener("change", () => loadKgSections(bookSel.value));
  document.getElementById("kg-btn-auto")?.addEventListener("click", () => startStage("auto"));
  document.getElementById("kg-btn-s1")?.addEventListener("click", () => startStage("structural"));
  document.getElementById("kg-btn-s3")?.addEventListener("click", () => startStage("raptor"));
  document.getElementById("kg-btn-s4")?.addEventListener("click", () => startStage("summary_ontology"));
  document.getElementById("kg-btn-copy-s3")?.addEventListener("click", () => copyPrompt("raptor"));
  document.getElementById("kg-btn-copy-s4")?.addEventListener("click", () => copyPrompt("summary_ontology"));
  document.getElementById("kg-btn-pause")?.addEventListener("click", async () => { await apiFetch("/v1/kg/pause", { method: "POST" }); refreshKg(false); });
  document.getElementById("kg-btn-resume")?.addEventListener("click", async () => { await apiFetch("/v1/kg/resume", { method: "POST" }); refreshKg(false); });
  document.getElementById("kg-btn-cancel")?.addEventListener("click", async () => { await apiFetch("/v1/kg/cancel", { method: "POST" }); refreshKg(false); });
  approveBtn?.addEventListener("click", async () => { await apiFetch("/v1/kg/approve", { method: "POST" }); refreshKg(false); });
  document.getElementById("kg-btn-verify-raptor")?.addEventListener("click", () => verifyStage("raptor"));
  document.getElementById("kg-btn-verify-onto")?.addEventListener("click", () => verifyStage("summary_ontology"));
})();
