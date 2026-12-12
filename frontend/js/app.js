/* Campus Placement Data Analytics & ML Dashboard Frontend */

let currentState = null;

const $ = (id) => document.getElementById(id);

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function formatINR(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "--";
  return "₹" + Math.round(Number(val)).toLocaleString("en-IN");
}

function showAlert(msg, kind = "error") {
  const banner = $("alertBanner");
  banner.className = "alert-banner" + (kind === "ok" ? " ok" : "");
  banner.innerHTML = msg;
  banner.classList.remove("hidden");
}

function hideAlert() {
  $("alertBanner").classList.add("hidden");
}

/* ---------- Interactive SVG Chart Renderer ---------- */
function attachTooltipHandlers(container) {
  const tip = $("chartTooltip");
  container.querySelectorAll("[data-tip]").forEach((el) => {
    el.addEventListener("mouseenter", (e) => {
      tip.textContent = el.getAttribute("data-tip");
      tip.classList.remove("hidden");
    });
    el.addEventListener("mousemove", (e) => {
      tip.style.left = `${e.clientX + 12}px`;
      tip.style.top = `${e.clientY - 28}px`;
    });
    el.addEventListener("mouseleave", () => tip.classList.add("hidden"));
  });
}

function renderSvgChart(spec) {
  if (!spec) return "";
  const W = 540;
  const H = 260;
  const pad = { top: 18, right: 20, bottom: 56, left: 48 };
  const innerW = W - pad.left - pad.right;
  const innerH = H - pad.top - pad.bottom;

  if (spec.type === "bar") {
    const labels = spec.labels || [];
    const values = spec.values || [];
    const colors = spec.colors || [];
    const maxV = Math.max(...values, 1) * 1.15;
    const barSlot = innerW / Math.max(labels.length, 1);
    const barW = Math.min(48, barSlot * 0.62);

    let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="240" aria-label="${escapeHtml(spec.title)}">`;
    // Grid lines
    for (let i = 0; i <= 4; i++) {
      const y = pad.top + innerH - (innerH * i) / 4;
      const tickVal = ((maxV * i) / 4).toFixed(0);
      svg += `<line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="3,3" />`;
      svg += `<text x="${pad.left - 6}" y="${y + 4}" text-anchor="end" font-size="10" fill="#64748b">${tickVal}</text>`;
    }

    labels.forEach((lbl, idx) => {
      const val = Number(values[idx] || 0);
      const bh = (val / maxV) * innerH;
      const x = pad.left + idx * barSlot + (barSlot - barW) / 2;
      const y = pad.top + innerH - bh;
      const color = colors[idx] || "#4f46e5";
      const shortLbl = lbl.length > 18 ? lbl.slice(0, 16) + "…" : lbl;
      svg += `
        <rect x="${x}" y="${y}" width="${barW}" height="${Math.max(bh, 1)}" rx="4" fill="${color}"
          data-tip="${escapeHtml(lbl)}: ${val.toFixed(1)}" style="cursor:pointer" />
        <text x="${x + barW / 2}" y="${y - 5}" text-anchor="middle" font-size="10" font-weight="700" fill="#0f172a">${val.toFixed(1)}</text>
        <text x="${x + barW / 2}" y="${pad.top + innerH + 14}" text-anchor="middle" font-size="9.5" fill="#334155">${escapeHtml(shortLbl)}</text>
      `;
    });
    svg += `</svg>`;
    return svg;
  }

  if (spec.type === "grouped_bar") {
    const labels = spec.labels || [];
    const series = spec.series || [];
    const allVals = series.flatMap((s) => s.values || []);
    const maxV = Math.max(...allVals, 1) * 1.15;
    const slotW = innerW / Math.max(labels.length, 1);
    const groupW = Math.min(68, slotW * 0.74);
    const barW = groupW / Math.max(series.length, 1) - 3;

    let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="240">`;
    for (let i = 0; i <= 4; i++) {
      const y = pad.top + innerH - (innerH * i) / 4;
      svg += `<line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="3,3" />`;
      svg += `<text x="${pad.left - 6}" y="${y + 4}" text-anchor="end" font-size="10" fill="#64748b">${((maxV * i) / 4).toFixed(0)}</text>`;
    }

    labels.forEach((lbl, idx) => {
      const gx = pad.left + idx * slotW + (slotW - groupW) / 2;
      series.forEach((s, si) => {
        const val = Number((s.values || [])[idx] || 0);
        const bh = (val / maxV) * innerH;
        const x = gx + si * (barW + 4);
        const y = pad.top + innerH - bh;
        svg += `
          <rect x="${x}" y="${y}" width="${barW}" height="${Math.max(bh, 1)}" rx="3" fill="${s.color || "#4f46e5"}"
            data-tip="${escapeHtml(lbl)} (${escapeHtml(s.name)}): ${val.toFixed(1)}%" style="cursor:pointer" />
          <text x="${x + barW / 2}" y="${y - 4}" text-anchor="middle" font-size="9" font-weight="700" fill="#0f172a">${val.toFixed(1)}</text>
        `;
      });
      svg += `<text x="${gx + groupW / 2}" y="${pad.top + innerH + 15}" text-anchor="middle" font-size="9.5" fill="#334155">${escapeHtml(lbl)}</text>`;
    });

    // Legend
    let lx = pad.left;
    series.forEach((s) => {
      svg += `<rect x="${lx}" y="${H - 18}" width="10" height="10" rx="2" fill="${s.color}" />`;
      svg += `<text x="${lx + 14}" y="${H - 9}" font-size="10" fill="#334155">${escapeHtml(s.name)}</text>`;
      lx += 110;
    });
    svg += `</svg>`;
    return svg;
  }

  if (spec.type === "horizontal_bar") {
    const labels = spec.labels || [];
    const values = spec.values || [];
    const colors = spec.colors || [];
    const maxV = Math.max(...values, 0.1) * 1.18;
    const leftPad = 185;
    const hInnerW = W - leftPad - 45;
    const rowH = (H - 30) / Math.max(labels.length, 1);

    let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="240">`;
    labels.forEach((lbl, idx) => {
      const val = Number(values[idx] || 0);
      const bw = (val / maxV) * hInnerW;
      const y = 14 + idx * rowH;
      const bh = Math.min(20, rowH * 0.65);
      const shortLbl = lbl.length > 26 ? lbl.slice(0, 24) + "…" : lbl;
      svg += `
        <text x="${leftPad - 8}" y="${y + bh / 2 + 4}" text-anchor="end" font-size="9.5" fill="#334155">${escapeHtml(shortLbl)}</text>
        <rect x="${leftPad}" y="${y}" width="${Math.max(bw, 2)}" height="${bh}" rx="4" fill="${colors[idx] || "#4f46e5"}"
          data-tip="${escapeHtml(lbl)}: ${val.toFixed(3)}" style="cursor:pointer" />
        <text x="${leftPad + bw + 6}" y="${y + bh / 2 + 4}" font-size="9.5" font-weight="700" fill="#0f172a">${val.toFixed(3)}</text>
      `;
    });
    svg += `</svg>`;
    return svg;
  }

  return "";
}

/* ---------- Dashboard Rendering ---------- */
function renderDashboard(state) {
  currentState = state;
  if (!state || !state.ready) return;

  const kpis = state.kpis || {};
  $("datasetSubtitle").textContent = `Dataset: ${state.dataset_name} · ${kpis.total_students} students · 3NF SQLite + scikit-learn`;

  // KPIs
  $("kpiTotal").textContent = kpis.total_students;
  $("kpiSplit").textContent = `${kpis.placed_count} placed / ${kpis.unplaced_count} unplaced`;
  $("kpiRate").textContent = `${kpis.placement_rate_pct}%`;
  $("kpiBaseline").textContent = `Majority baseline: ${kpis.majority_baseline_accuracy}%`;
  $("kpiSalary").textContent = formatINR(kpis.avg_placed_salary);
  $("kpiSalaryRange").textContent = `Range: ${formatINR(kpis.min_placed_salary)} – ${formatINR(kpis.max_placed_salary)}`;
  $("kpiModelAcc").textContent = `${kpis.best_model_accuracy}%`;
  $("kpiModelMeta").textContent = `${kpis.best_model_name} (F1: ${kpis.best_model_f1})`;
  $("kpiDuration").textContent = `${state.pipeline_duration_sec}s`;

  const warnCount = (state.small_sample_warnings || []).length;
  $("kpiGuardrailSummary").textContent = `Read-only SQL · ${warnCount} small-sample note(s)`;

  // LLM Badge
  const llm = state.llm_status || {};
  $("llmBadgeText").textContent =
    llm.provider === "anthropic" ? "Claude API Active" : llm.provider === "ollama" ? `Ollama (${llm.ollama_model})` : "Deterministic SQL Mode";

  // Findings
  const findingsHtml = (state.findings || [])
    .map((f) => {
      const warns = (f.warnings || [])
        .map((w) => `<div class="warn-inline">⚠ ${escapeHtml(w)}</div>`)
        .join("");
      return `
        <div class="finding-card">
          <div class="finding-top">
            <strong>${escapeHtml(f.title)}</strong>
            <button class="query-pill" data-qid="${escapeHtml(f.query_id)}" title="Click to jump to SQL">${escapeHtml(f.query_id)}</button>
          </div>
          <p>${escapeHtml(f.text)}</p>
          ${warns}
        </div>
      `;
    })
    .join("");
  $("findingsGrid").innerHTML = findingsHtml;
  $("limitationsBox").innerHTML =
    `<strong>Dataset Limitations & Honesty Guardrails:</strong> ` +
    (state.limitations || []).map(escapeHtml).join(" · ");

  // Charts + SQL Drawers
  const chartsHtml = (state.charts || [])
    .filter((c) => c.type !== "confusion_matrix")
    .map((c) => {
      const qObj = (state.sql_results || {})[c.query_id];
      const sqlBlock = qObj
        ? `<div class="sql-drawer hidden" id="drawer-${escapeHtml(c.id)}">
            <pre>${escapeHtml(qObj.sql)}</pre>
            <div>Returned ${qObj.row_count} rows in ${qObj.execution_ms} ms (${escapeHtml(qObj.query_id)})</div>
            ${renderMiniTable(qObj.columns, qObj.rows)}
          </div>`
        : "";
      const warns = qObj && qObj.small_sample_warnings && qObj.small_sample_warnings.length
        ? `<div class="warn-inline">⚠ ${escapeHtml(qObj.small_sample_warnings[0])}</div>`
        : "";
      return `
        <div class="chart-card">
          <div class="chart-card-head">
            <h3>${escapeHtml(c.title)}</h3>
            <div style="display:flex;gap:6px;">
              ${qObj ? `<button class="query-pill toggle-sql-btn" data-target="drawer-${escapeHtml(c.id)}">SQL</button>` : ""}
              ${c.image_url ? `<a class="query-pill" href="${escapeHtml(c.image_url)}" target="_blank">PNG</a>` : ""}
            </div>
          </div>
          <div class="chart-svg-wrap">${renderSvgChart(c)}</div>
          ${warns}
          ${sqlBlock}
        </div>
      `;
    })
    .join("");
  const chartsGrid = $("chartsGrid");
  chartsGrid.innerHTML = chartsHtml;
  attachTooltipHandlers(chartsGrid);

  chartsGrid.querySelectorAll(".toggle-sql-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = $(btn.getAttribute("data-target"));
      if (target) target.classList.toggle("hidden");
    });
  });

  // Factor Importance
  renderFactorTables(state.factor_importance || {});

  // ML Comparison & Confusion Matrix
  renderMLSection(state.ml_metrics || {}, state.salary_regression || {});

  // Predictor Options
  populatePredictorSelects(state.predictor_options || {});

  // DBMS & Profile
  renderDbmsAndProfile(state);
}

function renderMiniTable(columns, rows) {
  if (!columns || !columns.length) return "<p class='muted'>No rows</p>";
  const ths = columns.map((c) => `<th>${escapeHtml(c)}</th>`).join("");
  const trs = (rows || [])
    .slice(0, 15)
    .map((r) => `<tr>${columns.map((c) => `<td>${escapeHtml(r[c] ?? "NULL")}</td>`).join("")}</tr>`)
    .join("");
  return `<div class="table-scroll"><table class="data-table"><thead><tr>${ths}</tr></thead><tbody>${trs}</tbody></table></div>`;
}

function renderFactorTables(fi) {
  const pRows = fi.placement_correlations || [];
  $("placementFactorsTable").innerHTML = `
    <div class="table-scroll">
      <table class="data-table">
        <thead><tr><th>Factor</th><th>Corr (r)</th><th>p-value</th><th>Placed vs Unplaced</th></tr></thead>
        <tbody>
          ${pRows
            .map(
              (r) => `<tr>
                <td><strong>${escapeHtml(r.label)}</strong></td>
                <td>${r.correlation >= 0 ? "+" : ""}${r.correlation.toFixed(3)}</td>
                <td>${r.p_value}</td>
                <td>${r.type === "numeric" ? `${r.placed_mean} vs ${r.unplaced_mean}` : `Yes: ${r.placed_mean}% vs No: ${r.unplaced_mean}%`}</td>
              </tr>`
            )
            .join("")}
        </tbody>
      </table>
    </div>
  `;

  const sRows = fi.salary_correlations || [];
  $("salaryFactorsTable").innerHTML = sRows.length
    ? `<div class="table-scroll">
        <table class="data-table">
          <thead><tr><th>Factor</th><th>Corr (r)</th><th>p-value</th><th>Direction</th></tr></thead>
          <tbody>
            ${sRows
              .map(
                (r) => `<tr>
                  <td><strong>${escapeHtml(r.label)}</strong></td>
                  <td>${r.correlation >= 0 ? "+" : ""}${r.correlation.toFixed(3)}</td>
                  <td>${r.p_value}</td>
                  <td>${escapeHtml(r.direction)}</td>
                </tr>`
              )
              .join("")}
          </tbody>
        </table>
      </div>
      <p class="muted" style="margin-top:6px;">Sample size: ${fi.placed_sample_size_for_salary} placed students. ${escapeHtml(fi.note || "")}</p>`
    : `<p class="muted">Salary correlations unavailable.</p>`;
}

function renderMLSection(ml, salReg) {
  $("mlGuardNote").textContent =
    `Train=${ml.train_size}, Test=${ml.test_size} (seed=${ml.random_seed}) · ` +
    `Excluded for leakage: ${(ml.excluded_for_leakage || []).join(", ")} · ` +
    (ml.fairness_note || "");

  $("chkIncludeGender").checked = !ml.gender_excluded;

  const comp = ml.comparison || [];
  $("mlComparisonTable").innerHTML = `
    <table class="data-table">
      <thead>
        <tr>
          <th>Model</th>
          <th>5-Fold CV Acc</th>
          <th>Test Acc</th>
          <th>Precision</th>
          <th>Recall</th>
          <th>F1</th>
          <th>ROC-AUC</th>
        </tr>
      </thead>
      <tbody>
        ${comp
          .map(
            (m) => `<tr class="${m.model_name === ml.best_model_name ? "best-row" : ""}">
              <td>${escapeHtml(m.model_name)} ${m.model_name === ml.best_model_name ? '<span class="tag tag-ok">Best</span>' : ""}</td>
              <td>${m.cv_accuracy_mean}% ± ${m.cv_accuracy_std}%</td>
              <td><strong>${m.test_accuracy}%</strong></td>
              <td>${m.precision}</td>
              <td>${m.recall}</td>
              <td>${m.f1_score}</td>
              <td>${m.roc_auc}</td>
            </tr>`
          )
          .join("")}
      </tbody>
    </table>
    <p class="muted" style="margin-top:8px;">Majority-class baseline (${escapeHtml(ml.majority_class)}): <strong>${ml.majority_baseline_accuracy}%</strong>. Best model exceeds baseline by <strong>+${((ml.best_model?.test_accuracy || 0) - (ml.majority_baseline_accuracy || 0)).toFixed(2)} pts</strong>.</p>
  `;

  // Salary Regression box
  if (salReg && salReg.available) {
    $("salaryRegBox").innerHTML = `
      <h3>Salary Prediction Model (Placed Students Only, n=${salReg.sample_size})</h3>
      <p class="muted" style="margin-bottom:8px;">Best Regressor: <strong>${escapeHtml(salReg.best_model_name)}</strong> · R² = <strong>${salReg.r2_score}</strong> · MAE = <strong>${formatINR(salReg.mae)}</strong></p>
      <p class="muted">${escapeHtml(salReg.note || "")}</p>
    `;
  } else {
    $("salaryRegBox").innerHTML = `<p class="muted">Salary regression unavailable.</p>`;
  }

  // Confusion Matrix
  const cm = ml.best_model?.confusion_matrix;
  if (cm) {
    $("cmTitle").textContent = `Confusion Matrix — ${ml.best_model_name} (n=${ml.test_size})`;
    $("confusionMatrixViz").innerHTML = `
      <div class="cm-grid">
        <div></div>
        <div><strong>Pred: Not Placed</strong></div>
        <div><strong>Pred: Placed</strong></div>
        <div><strong>Actual: Not Placed</strong></div>
        <div class="cm-cell" style="background:#dbeafe;color:#1e3a8a;">${cm.tn}<small>True Neg</small></div>
        <div class="cm-cell" style="background:#ffe4e6;color:#9f1239;">${cm.fp}<small>False Pos</small></div>
        <div><strong>Actual: Placed</strong></div>
        <div class="cm-cell" style="background:#fef3c7;color:#92400e;">${cm.fn}<small>False Neg</small></div>
        <div class="cm-cell" style="background:#d1fae5;color:#065f46;">${cm.tp}<small>True Pos</small></div>
      </div>
    `;
  }

  // Feature importance bars
  const fimp = (ml.feature_importance || []).slice(0, 6);
  const maxImp = Math.max(...fimp.map((x) => x.importance_pct), 1);
  $("modelFeatureImp").innerHTML = fimp
    .map(
      (x) => `<div class="imp-bar-row">
        <span class="imp-bar-label" title="${escapeHtml(x.label)}">${escapeHtml(x.label)}</span>
        <div class="imp-bar-track"><div class="imp-bar-fill" style="width:${(x.importance_pct / maxImp) * 100}%"></div></div>
        <span style="width:42px;text-align:right;font-weight:700;">${x.importance_pct}%</span>
      </div>`
    )
    .join("");
}

function populatePredictorSelects(opts) {
  const fill = (selId, items) => {
    const sel = $(selId);
    if (!sel || !items || !items.length) return;
    const prev = sel.value;
    sel.innerHTML = items.map((v) => `<option value="${escapeHtml(v)}">${escapeHtml(v)}</option>`).join("");
    if (items.includes(prev)) sel.value = prev;
  };
  fill("selDegreeT", opts.degree_t);
  fill("selSpec", opts.specialisation);
  fill("selHscS", opts.hsc_s);
}

function renderDbmsAndProfile(state) {
  const db = state.db_info || {};
  const counts = db.row_counts || {};
  const schema = db.schema || {};

  $("dbmsSchemaBox").innerHTML = `
    <div class="table-scroll">
      <table class="data-table">
        <thead><tr><th>SQLite Object</th><th>Type</th><th>Rows</th><th>Columns</th></tr></thead>
        <tbody>
          ${Object.entries(schema)
            .map(([name, cols]) => {
              const objType = cols[0]?.object_type || "table";
              const rowCount = counts[name] ?? counts[`${name}_view`] ?? "-";
              const colNames = cols.map((c) => c.name).join(", ");
              return `<tr>
                <td><strong>${escapeHtml(name)}</strong></td>
                <td>${escapeHtml(objType)}</td>
                <td>${rowCount}</td>
                <td style="font-size:0.75rem;color:#475569;">${escapeHtml(colNames)}</td>
              </tr>`;
            })
            .join("")}
        </tbody>
      </table>
    </div>
  `;

  const mappings = state.mapping?.mappings || {};
  const cleanActions = state.cleaning?.actions || [];
  $("cleaningMappingBox").innerHTML = `
    <div class="table-scroll">
      <table class="data-table">
        <thead><tr><th>Project Concept</th><th>Dataset Column</th><th>Confidence</th></tr></thead>
        <tbody>
          ${Object.entries(mappings)
            .filter(([, v]) => v.column)
            .map(
              ([k, v]) => `<tr>
                <td><strong>${escapeHtml(k)}</strong></td>
                <td><code>${escapeHtml(v.column)}</code></td>
                <td>${Math.round(v.confidence * 100)}%</td>
              </tr>`
            )
            .join("")}
        </tbody>
      </table>
    </div>
    <ul style="margin:8px 0 0;padding-left:18px;font-size:0.8rem;color:#334155;">
      ${cleanActions.map((a) => `<li>${escapeHtml(a)}</li>`).join("")}
    </ul>
  `;

  const profCols = state.profile?.columns || [];
  $("profileTableWrap").innerHTML = `
    <p class="muted" style="margin-bottom:8px;">
      Rows: <strong>${state.profile?.row_count}</strong> ·
      Columns: <strong>${state.profile?.column_count}</strong> ·
      Duplicates: <strong>${state.profile?.duplicate_count}</strong> ·
      Missing cells: <strong>${state.profile?.total_missing_cells}</strong>
    </p>
    <div class="table-scroll">
      <table class="data-table">
        <thead><tr><th>Column</th><th>Type</th><th>Missing</th><th>Summary</th></tr></thead>
        <tbody>
          ${profCols
            .map((c) => {
              const summary = c.stats
                ? `mean=${c.stats.mean}, min=${c.stats.min}, max=${c.stats.max}`
                : Object.entries(c.top_values || {})
                    .slice(0, 3)
                    .map(([k, v]) => `${k}(${v})`)
                    .join(", ");
              return `<tr>
                <td><strong>${escapeHtml(c.name)}</strong>${c.anonymised_for_llm ? ' <span class="tag tag-info">ID</span>' : ""}</td>
                <td>${escapeHtml(c.dtype)}</td>
                <td>${c.missing_count} (${c.missing_pct}%)</td>
                <td style="font-size:0.76rem;">${escapeHtml(summary)}</td>
              </tr>`;
            })
            .join("")}
        </tbody>
      </table>
    </div>
  `;

  renderAuditLog(state.sql_audit_log || []);
}

function renderAuditLog(entries) {
  $("auditLogTableWrap").innerHTML = `
    <div class="table-scroll">
      <table class="data-table">
        <thead><tr><th>Query ID</th><th>Question</th><th>Rows</th><th>Time (ms)</th><th>SQL</th></tr></thead>
        <tbody>
          ${entries
            .map(
              (e) => `<tr>
                <td><code>${escapeHtml(e.query_id)}</code></td>
                <td>${escapeHtml(e.question)}</td>
                <td>${e.row_count}</td>
                <td>${e.execution_ms}</td>
                <td style="font-family:monospace;font-size:0.74rem;">${escapeHtml(e.sql)}</td>
              </tr>`
            )
            .join("")}
        </tbody>
      </table>
    </div>
  `;
}

/* ---------- Actions & Event Listeners ---------- */
async function loadDashboard() {
  const res = await fetch("/api/dashboard");
  const data = await res.json();
  if (data.ready) renderDashboard(data);
}

$("btnLoadSample").addEventListener("click", async () => {
  hideAlert();
  $("mappingPanel").classList.add("hidden");
  $("btnLoadSample").disabled = true;
  $("btnLoadSample").textContent = "Running Pipeline...";
  try {
    const includeGender = $("chkIncludeGender").checked;
    const res = await fetch(`/api/load-sample?include_gender=${includeGender}`, { method: "POST" });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Failed to load sample");
    renderDashboard(data);
    showAlert(`Loaded Kaggle dataset (${data.kpis.total_students} rows) and completed full SQL + ML pipeline in ${data.pipeline_duration_sec}s.`, "ok");
  } catch (err) {
    showAlert(err.message);
  } finally {
    $("btnLoadSample").disabled = false;
    $("btnLoadSample").textContent = "Load Kaggle Dataset";
  }
});

$("csvFileInput").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  hideAlert();
  const fd = new FormData();
  fd.append("file", file);
  fd.append("auto_run", "true");
  fd.append("include_gender", String($("chkIncludeGender").checked));

  try {
    const res = await fetch("/api/upload", { method: "POST", body: fd });
    const data = await res.json();
    if (data.status === "completed") {
      $("mappingPanel").classList.add("hidden");
      renderDashboard(data.dashboard);
      showAlert(`Uploaded '${file.name}' and completed pipeline automatically.`, "ok");
    } else if (data.status === "validation_error" && data.needs_target_selection) {
      openMappingPanel(data.mapping, data.errors.join(" "), true);
    } else if (data.status === "validation_error") {
      showAlert(data.errors.join("<br/>"));
    } else if (data.status === "needs_mapping_confirmation") {
      openMappingPanel(data.mapping, "Some column mappings have lower confidence. Please verify before running.", false);
    }
  } catch (err) {
    showAlert("Upload failed: " + err.message);
  } finally {
    e.target.value = "";
  }
});

function openMappingPanel(mapping, reason, needTarget) {
  $("mappingPanel").classList.remove("hidden");
  $("mappingReason").textContent = reason;
  const cols = mapping?.available_columns || [];
  const maps = mapping?.mappings || {};
  const concepts = ["target", "cgpa", "internships", "skills", "branch", "specialisation", "salary"];
  const optionsHtml = [`<option value="">-- Not mapped --</option>`]
    .concat(cols.map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`))
    .join("");

  $("mappingFormGrid").innerHTML = concepts
    .map((concept) => {
      const currentCol = maps[concept]?.column || "";
      return `<label class="mapping-item">
        <span>${escapeHtml(concept.toUpperCase())} ${concept === "target" && needTarget ? "(Required)" : ""}</span>
        <select data-concept="${escapeHtml(concept)}">${optionsHtml}</select>
      </label>`;
    })
    .join("");

  concepts.forEach((concept) => {
    const sel = $("mappingFormGrid").querySelector(`select[data-concept="${concept}"]`);
    if (sel && maps[concept]?.column) sel.value = maps[concept].column;
  });
}

$("btnConfirmMapping").addEventListener("click", async () => {
  const override = {};
  let targetCol = null;
  $("mappingFormGrid")
    .querySelectorAll("select")
    .forEach((sel) => {
      const concept = sel.getAttribute("data-concept");
      if (sel.value) {
        override[concept] = sel.value;
        if (concept === "target") targetCol = sel.value;
      }
    });
  if (!targetCol) {
    showAlert("Please select a placement status target column.");
    return;
  }
  const res = await fetch("/api/confirm-mapping", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      target_column: targetCol,
      mapping_override: override,
      include_gender: $("chkIncludeGender").checked,
    }),
  });
  const data = await res.json();
  if (data.status === "completed") {
    $("mappingPanel").classList.add("hidden");
    hideAlert();
    renderDashboard(data.dashboard);
    showAlert("Column mapping confirmed and pipeline completed!", "ok");
  }
});

$("btnCancelMapping").addEventListener("click", () => $("mappingPanel").classList.add("hidden"));

$("chkIncludeGender").addEventListener("change", async (e) => {
  const res = await fetch("/api/retrain", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ include_gender: e.target.checked }),
  });
  const data = await res.json();
  if (data.ready) renderDashboard(data);
});

/* Predictor */
async function runPrediction() {
  const fd = new FormData($("predictForm"));
  const payload = Object.fromEntries(fd.entries());
  ["degree_p", "ssc_p", "hsc_p", "mba_p", "etest_p"].forEach((k) => {
    payload[k] = Number(payload[k]);
  });

  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) {
    $("predictResult").innerHTML = `<div class="alert-banner">${escapeHtml(data.detail)}</div>`;
    return;
  }

  const isPlaced = data.prediction === "Placed";
  const barColor = isPlaced ? "#10b981" : "#f43f5e";
  const salHtml = data.salary_estimate
    ? `<div class="subcard" style="margin-top:10px;background:#fff;">
        <strong>Estimated Salary (if Placed):</strong> ${formatINR(data.salary_estimate.predicted_salary)}
        <div class="muted">Expected range: ${formatINR(data.salary_estimate.range_low)} – ${formatINR(data.salary_estimate.range_high)}</div>
      </div>`
    : "";

  const factorHtml = (data.factor_comparison || [])
    .map(
      (f) => `<tr>
        <td>${escapeHtml(f.factor)}</td>
        <td><strong>${escapeHtml(f.student_value)}</strong></td>
        <td>${escapeHtml(f.placed_avg)}</td>
        <td>${escapeHtml(f.delta)}</td>
      </tr>`
    )
    .join("");

  $("predictResult").innerHTML = `
    <div class="gauge-box">
      <div>
        <span class="kpi-label">Placement Prediction (${escapeHtml(data.model_used)})</span>
        <div class="prob-big" style="color:${barColor};">${data.placement_probability}%</div>
      </div>
      <span class="tag ${isPlaced ? "tag-ok" : "tag-danger"}" style="font-size:0.9rem;padding:6px 14px;">
        ${escapeHtml(data.prediction)} (${escapeHtml(data.confidence_band)} confidence)
      </span>
    </div>
    <div class="prob-bar-track">
      <div class="prob-bar-fill" style="width:${data.placement_probability}%;background:${barColor};"></div>
    </div>
    ${salHtml}
    <h3 style="margin-top:12px;">Profile Comparison vs Placed Students</h3>
    <table class="data-table">
      <thead><tr><th>Factor</th><th>Input</th><th>Placed Avg</th><th>Delta</th></tr></thead>
      <tbody>${factorHtml}</tbody>
    </table>
  `;
}

$("predictForm").addEventListener("submit", (e) => {
  e.preventDefault();
  runPrediction();
});

$("btnPresetStrong").addEventListener("click", () => {
  const form = $("predictForm");
  form.degree_p.value = 78.0;
  form.ssc_p.value = 82.0;
  form.hsc_p.value = 80.0;
  form.mba_p.value = 70.0;
  form.etest_p.value = 86.0;
  form.workex.value = "Yes";
  form.degree_t.value = "Sci&Tech";
  form.specialisation.value = "Mkt&Fin";
  runPrediction();
});

$("btnPresetRisk").addEventListener("click", () => {
  const form = $("predictForm");
  form.degree_p.value = 54.0;
  form.ssc_p.value = 52.0;
  form.hsc_p.value = 50.0;
  form.mba_p.value = 55.0;
  form.etest_p.value = 56.0;
  form.workex.value = "No";
  form.degree_t.value = "Comm&Mgmt";
  form.specialisation.value = "Mkt&HR";
  runPrediction();
});

/* Ask Data (NL-to-SQL & Safe SQL Console) */
async function submitQuestion(qText) {
  const out = $("askOutput");
  out.classList.remove("hidden");
  out.innerHTML = `<p class="muted">Translating and executing read-only SQL...</p>`;

  const res = await fetch("/api/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question: qText }),
  });
  const data = await res.json();

  if (!data.ok) {
    out.innerHTML = `
      <div class="alert-banner">
        <strong>${data.blocked ? "Blocked by Read-Only Security Guardrail" : "Query Error"}:</strong>
        ${escapeHtml(data.error || data.detail)}
      </div>
      <div class="sql-drawer" style="margin-top:8px;"><pre>${escapeHtml(data.sql || qText)}</pre></div>
    `;
    return;
  }

  const warns = (data.small_sample_warnings || [])
    .map((w) => `<div class="warn-inline">⚠ ${escapeHtml(w)}</div>`)
    .join("");

  const chartSvg = data.chart_spec
    ? `<div class="chart-svg-wrap" style="margin-top:10px;">${renderSvgChart(data.chart_spec)}</div>`
    : "";

  out.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;">
      <strong>${escapeHtml(data.answer)}</strong>
      <span class="tag tag-info">${escapeHtml(data.mode)} · ${data.execution_ms} ms</span>
    </div>
    ${warns}
    <div class="sql-drawer" style="margin-bottom:10px;"><pre>${escapeHtml(data.sql)}</pre></div>
    ${renderMiniTable(data.columns, data.rows)}
    ${chartSvg}
  `;
  attachTooltipHandlers(out);
  if (currentState) {
    const dashRes = await fetch("/api/dashboard");
    const dashData = await dashRes.json();
    if (dashData.sql_audit_log) renderAuditLog(dashData.sql_audit_log);
  }
}

$("askForm").addEventListener("submit", (e) => {
  e.preventDefault();
  submitQuestion($("askInput").value);
});

document.querySelectorAll(".chip[data-q]").forEach((chip) => {
  chip.addEventListener("click", () => {
    const q = chip.getAttribute("data-q");
    $("askInput").value = q;
    submitQuestion(q);
  });
});

/* LLM Modal */
$("btnLlmModal").addEventListener("click", () => $("llmModal").classList.remove("hidden"));
$("btnCloseLlmModal").addEventListener("click", () => $("llmModal").classList.add("hidden"));
$("llmConfigForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const fd = new FormData(e.target);
  const payload = Object.fromEntries(fd.entries());
  if (!payload.anthropic_api_key) delete payload.anthropic_api_key;
  const res = await fetch("/api/llm-config", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const status = await res.json();
  $("llmModal").classList.add("hidden");
  $("llmBadgeText").textContent =
    status.provider === "anthropic" ? "Claude API Active" : status.provider === "ollama" ? `Ollama (${status.ollama_model})` : "Deterministic SQL Mode";
  showAlert(`LLM Orchestrator set to: ${status.provider}`, "ok");
});

/* Init */
window.addEventListener("DOMContentLoaded", async () => {
  await loadDashboard();
  await runPrediction();
});
