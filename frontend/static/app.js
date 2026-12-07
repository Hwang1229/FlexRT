"use strict";
/* EUV-RadHydro 工作台 —— 前端逻辑。无第三方依赖。 */

var S = {
  cfg: null, schema: null, params: {}, job: null,
  logOffset: 0, poll: null, listTimer: null, pvTimer: null, lastPv: null
};

function $(id) { return document.getElementById(id); }
function el(tag, attrs, kids) {
  var n = document.createElement(tag);
  if (attrs) for (var k in attrs) {
    if (k === "class") n.className = attrs[k];
    else if (k === "text") n.textContent = attrs[k];
    else if (k === "html") n.innerHTML = attrs[k];
    else n.setAttribute(k, attrs[k]);
  }
  (kids || []).forEach(function (c) { if (c) n.appendChild(c); });
  return n;
}
function svgEl(tag, attrs) {
  var n = document.createElementNS("http://www.w3.org/2000/svg", tag);
  if (attrs) for (var k in attrs) n.setAttribute(k, attrs[k]);
  return n;
}
function fmt(v, d) {
  if (v === null || v === undefined || v === "") return "—";
  if (typeof v === "number") {
    if (!isFinite(v)) return "—";
    if (v === 0) return "0";
    var a = Math.abs(v);
    if (a >= 1e6 || a < 1e-3) return v.toExponential(3);
    return v.toPrecision(d || 6);
  }
  return String(v);
}
function api(path, opts) {
  return fetch(path, opts).then(function (r) {
    return r.text().then(function (t) {
      try { return JSON.parse(t); } catch (e) { return { error: t }; }
    });
  });
}

/* ------------------------------------------------------------ 配色与绘图 */
var STOPS = [[68,1,84],[59,82,139],[33,145,140],[94,201,98],[253,231,37]];
function colormap(t) {
  t = Math.max(0, Math.min(1, t));
  var x = t * (STOPS.length - 1), i = Math.min(Math.floor(x), STOPS.length - 2), f = x - i;
  var a = STOPS[i], b = STOPS[i + 1];
  return "rgb(" + Math.round(a[0] + (b[0] - a[0]) * f) + "," +
    Math.round(a[1] + (b[1] - a[1]) * f) + "," + Math.round(a[2] + (b[2] - a[2]) * f) + ")";
}

function plotBox(parent, title, right) {
  var box = el("div", { class: "plot" });
  var head = el("div", { class: "t" }, [el("span", { text: title })]);
  if (right) head.appendChild(el("span", { text: right }));
  box.appendChild(head);
  parent.appendChild(box);
  return box;
}

/* data: [j][i], j 沿 y（自下而上），i 沿 x */
function drawHeatmap(parent, o) {
  var nx = o.nx, ny = o.ny, d = o.data;
  var W = 300, H = Math.max(120, Math.round(300 * ny / Math.max(nx, 1)));
  var cv = el("canvas", { width: W, height: H });
  var box = plotBox(parent, o.title, o.right || "");
  box.appendChild(cv);
  var ctx = cv.getContext("2d");
  var vmin = o.vmin, vmax = o.vmax;
  if (vmin === undefined || vmax === undefined) {
    vmin = Infinity; vmax = -Infinity;
    for (var j = 0; j < ny; j++) for (var i = 0; i < nx; i++) {
      var v = d[j][i];
      var w = o.log ? Math.log10(Math.max(v, 1e-300)) : v;
      if (w < vmin) vmin = w;
      if (w > vmax) vmax = w;
    }
  } else if (o.log) { vmin = Math.log10(Math.max(vmin, 1e-300)); vmax = Math.log10(Math.max(vmax, 1e-300)); }
  var cw = W / nx, ch = H / ny;
  for (var jj = 0; jj < ny; jj++) {
    for (var ii = 0; ii < nx; ii++) {
      var val = d[jj][ii];
      var t = (o.log ? Math.log10(Math.max(val, 1e-300)) : val);
      var tt = (vmax > vmin) ? (t - vmin) / (vmax - vmin) : 0.5;
      ctx.fillStyle = colormap(tt);
      ctx.fillRect(Math.floor(ii * cw), Math.floor((ny - 1 - jj) * ch), Math.ceil(cw), Math.ceil(ch));
    }
  }
  var lo = o.log ? Math.pow(10, vmin) : vmin, hi = o.log ? Math.pow(10, vmax) : vmax;
  box.appendChild(el("div", { class: "note",
    text: "x: " + (o.xlabel || "") + "  y: " + (o.ylabel || "") +
      "   范围 " + fmt(lo, 4) + " … " + fmt(hi, 4) + (o.log ? "（对数色标）" : "") }));
  if (o.note) box.appendChild(el("div", { class: "note", text: o.note }));
  return box;
}

function drawLines(parent, o) {
  var W = 320, H = 200, m = { l: 46, r: 10, t: 8, b: 30 };
  var svg = svgEl("svg", { viewBox: "0 0 " + W + " " + H, preserveAspectRatio: "none" });
  var box = plotBox(parent, o.title, o.right || "");
  box.appendChild(svg);
  var series = o.series.filter(function (s) { return s.xs && s.xs.length; });
  if (!series.length) { box.appendChild(el("div", { class: "note", text: "无数据" })); return box; }
  var xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
  series.forEach(function (s) {
    s.xs.forEach(function (x, i) {
      var xx = o.logx ? Math.log10(Math.max(x, 1e-300)) : x;
      var y = s.ys[i];
      var yy = o.logy ? Math.log10(Math.max(y, 1e-300)) : y;
      if (xx < xmin) xmin = xx; if (xx > xmax) xmax = xx;
      if (yy < ymin) ymin = yy; if (yy > ymax) ymax = yy;
    });
  });
  if (xmax === xmin) xmax = xmin + 1;
  if (ymax === ymin) ymax = ymin + 1;
  function X(v) { return m.l + (W - m.l - m.r) * (v - xmin) / (xmax - xmin); }
  function Y(v) { return H - m.b - (H - m.t - m.b) * (v - ymin) / (ymax - ymin); }
  var colors = ["#4da3ff", "#f0883e", "#3fb950", "#bc8cff"];
  series.forEach(function (s, k) {
    var pts = s.xs.map(function (x, i) {
      var xx = o.logx ? Math.log10(Math.max(x, 1e-300)) : x;
      var yy = o.logy ? Math.log10(Math.max(s.ys[i], 1e-300)) : s.ys[i];
      return X(xx) + "," + Y(yy);
    }).join(" ");
    svg.appendChild(svgEl("polyline", { points: pts, fill: "none",
      stroke: colors[k % colors.length], "stroke-width": 1.6 }));
  });
  svg.appendChild(svgEl("line", { x1: m.l, y1: H - m.b, x2: W - m.r, y2: H - m.b, stroke: "#3a4658" }));
  svg.appendChild(svgEl("line", { x1: m.l, y1: m.t, x2: m.l, y2: H - m.b, stroke: "#3a4658" }));
  var t1 = svgEl("text", { x: m.l, y: H - 8, fill: "#8b98a9", "font-size": 10 });
  t1.textContent = fmt(o.logx ? Math.pow(10, xmin) : xmin, 3);
  svg.appendChild(t1);
  var t2 = svgEl("text", { x: W - m.r, y: H - 8, fill: "#8b98a9", "font-size": 10, "text-anchor": "end" });
  t2.textContent = fmt(o.logx ? Math.pow(10, xmax) : xmax, 3);
  svg.appendChild(t2);
  var t3 = svgEl("text", { x: 4, y: m.t + 8, fill: "#8b98a9", "font-size": 10 });
  t3.textContent = fmt(o.logy ? Math.pow(10, ymax) : ymax, 3);
  svg.appendChild(t3);
  var t4 = svgEl("text", { x: 4, y: H - m.b, fill: "#8b98a9", "font-size": 10 });
  t4.textContent = fmt(o.logy ? Math.pow(10, ymin) : ymin, 3);
  svg.appendChild(t4);
  box.appendChild(el("div", { class: "note",
    text: "x: " + (o.xlabel || "") + "   y: " + (o.ylabel || "") +
      (o.logx ? "（x 对数）" : "") + (o.logy ? "（y 对数）" : "") }));
  if (series.length > 1) {
    box.appendChild(el("div", { class: "note",
      text: series.map(function (s, k) { return "■ " + s.label; }).join("   ") }));
  }
  if (o.note) box.appendChild(el("div", { class: "note", text: o.note }));
  return box;
}

function drawBars(parent, o) {
  var W = 320, H = 200, m = { l: 46, r: 10, t: 8, b: 30 };
  var svg = svgEl("svg", { viewBox: "0 0 " + W + " " + H, preserveAspectRatio: "none" });
  var box = plotBox(parent, o.title, o.right || "");
  box.appendChild(svg);
  var items = o.items;
  if (!items || !items.length) { box.appendChild(el("div", { class: "note", text: "无数据" })); return box; }
  var xmin = Math.log10(Math.max(items[0].x0, 1e-300));
  var xmax = Math.log10(Math.max(items[items.length - 1].x1, 1e-300));
  if (xmax === xmin) xmax = xmin + 1;
  var ymax = 0;
  items.forEach(function (it) { if (it.value > ymax) ymax = it.value; });
  if (ymax <= 0) ymax = 1;
  function X(v) { return m.l + (W - m.l - m.r) * (Math.log10(Math.max(v, 1e-300)) - xmin) / (xmax - xmin); }
  function Y(v) { return H - m.b - (H - m.t - m.b) * (v / ymax); }
  if (o.highlight) {
    svg.appendChild(svgEl("rect", { x: X(o.highlight[0]), y: m.t,
      width: Math.max(1, X(o.highlight[1]) - X(o.highlight[0])), height: H - m.t - m.b,
      fill: "#e3b341", opacity: 0.13 }));
  }
  items.forEach(function (it) {
    var inb = o.highlight && it.x1 > o.highlight[0] && it.x0 < o.highlight[1];
    svg.appendChild(svgEl("rect", { x: X(it.x0) + 0.5, y: Y(it.value),
      width: Math.max(1, X(it.x1) - X(it.x0) - 1), height: Math.max(0, H - m.b - Y(it.value)),
      fill: inb ? "#e3b341" : "#4da3ff" }));
  });
  svg.appendChild(svgEl("line", { x1: m.l, y1: H - m.b, x2: W - m.r, y2: H - m.b, stroke: "#3a4658" }));
  svg.appendChild(svgEl("line", { x1: m.l, y1: m.t, x2: m.l, y2: H - m.b, stroke: "#3a4658" }));
  var t1 = svgEl("text", { x: m.l, y: H - 8, fill: "#8b98a9", "font-size": 10 });
  t1.textContent = fmt(items[0].x0, 3); svg.appendChild(t1);
  var t2 = svgEl("text", { x: W - m.r, y: H - 8, fill: "#8b98a9", "font-size": 10, "text-anchor": "end" });
  t2.textContent = fmt(items[items.length - 1].x1, 3); svg.appendChild(t2);
  var t3 = svgEl("text", { x: 4, y: m.t + 8, fill: "#8b98a9", "font-size": 10 });
  t3.textContent = fmt(ymax, 3); svg.appendChild(t3);
  box.appendChild(el("div", { class: "note",
    text: "x: " + (o.xlabel || "") + "（对数）   y: " + (o.ylabel || "") +
      (o.highlight ? "   黄色 = 带内窗口" : "") }));
  if (o.note) box.appendChild(el("div", { class: "note", text: o.note }));
  return box;
}

function card(parent, k, v, n) {
  var c = el("div", { class: "card" }, [
    el("div", { class: "k", text: k }),
    el("div", { class: "v", text: v }),
    n ? el("div", { class: "n", text: n }) : null
  ]);
  parent.appendChild(c);
  return c;
}

function table(parent, head, rows) {
  var t = el("table");
  var tr = el("tr");
  head.forEach(function (h) { tr.appendChild(el("th", { text: h })); });
  t.appendChild(tr);
  rows.forEach(function (r) {
    var row = el("tr");
    r.forEach(function (c, i) {
      row.appendChild(el("td", { class: i > 0 ? "num" : "", text: c }));
    });
    t.appendChild(row);
  });
  parent.appendChild(t);
}

/* ------------------------------------------------------------ 表单 */
function visibleFor(f) {
  if (!f.show_if) return true;
  for (var k in f.show_if) {
    var want = f.show_if[k], cur = S.params[k];
    if (Array.isArray(want)) { if (want.indexOf(cur) < 0) return false; }
    else if (want === true) { if (!cur) return false; }
    else if (want === false) { if (cur) return false; }
    else if (String(cur) !== String(want)) return false;
  }
  return true;
}

function renderForm() {
  var root = $("form");
  root.innerHTML = "";
  S.schema.groups.forEach(function (g) {
    var d = el("details", { class: "group" });
    d.open = (g.group === "stage" || g.group === "prepulse" || g.group === "domain" ||
              g.group === "radiation" || g.group === "run");
    d.appendChild(el("summary", { text: g.title }));
    var box = el("div", { class: "fields" });
    g.fields.forEach(function (f) {
      var wrap = el("div", { class: "field", "data-key": f.key });
      var lab = el("label", { text: f.label });
      var ctl;
      if (f.type === "select") {
        ctl = el("select");
        f.options.forEach(function (o) {
          var op = el("option", { value: o[0], text: o[1] });
          if (String(S.params[f.key]) === String(o[0])) op.selected = true;
          ctl.appendChild(op);
        });
      } else if (f.type === "checkbox") {
        ctl = el("input", { type: "checkbox" });
        ctl.checked = !!S.params[f.key];
      } else if (f.type === "textarea") {
        ctl = el("textarea");
        ctl.value = S.params[f.key] || "";
      } else if (f.type === "log") {
        ctl = el("div", { class: "row" });
        var rng = el("input", { type: "range", min: 0, max: 1000, step: 1 });
        var num = el("input", { type: "number", class: "logval" });
        num.value = S.params[f.key];
        var lmin = Math.log10(f.min), lmax = Math.log10(f.max);
        rng.value = Math.round(1000 * (Math.log10(S.params[f.key]) - lmin) / (lmax - lmin));
        rng.addEventListener("input", function () {
          var v = Math.pow(10, lmin + (lmax - lmin) * rng.value / 1000);
          v = Number(v.toPrecision(3));
          num.value = v; S.params[f.key] = v; schedulePreview();
        });
        num.addEventListener("input", function () {
          var v = parseFloat(num.value);
          if (isFinite(v) && v > 0) {
            S.params[f.key] = v;
            rng.value = Math.round(1000 * (Math.log10(v) - lmin) / (lmax - lmin));
            schedulePreview();
          }
        });
        ctl.appendChild(rng); ctl.appendChild(num);
      } else {
        ctl = el("input", { type: f.type === "int" ? "number" : (f.type === "number" ? "number" : "text") });
        if (f.type === "int") ctl.step = 1;
        ctl.value = S.params[f.key];
      }
      if (f.type !== "log") {
        ctl.addEventListener("input", function () { readField(f, ctl); });
        ctl.addEventListener("change", function () { readField(f, ctl); });
      }
      wrap.appendChild(lab);
      var right = el("div", { class: "row" });
      right.appendChild(ctl);
      if (f.unit) right.appendChild(el("span", { class: "unit", text: f.unit }));
      wrap.appendChild(right);
      if (f.help) wrap.appendChild(el("div", { class: "help", text: f.help }));
      box.appendChild(wrap);
    });
    d.appendChild(box);
    root.appendChild(d);
  });
  applyShowIf();
}

function readField(f, ctl) {
  var v;
  if (f.type === "checkbox") v = ctl.checked;
  else if (f.type === "number" || f.type === "int") {
    v = parseFloat(ctl.value);
    if (!isFinite(v)) v = f.default;
  } else v = ctl.value;
  S.params[f.key] = v;
  applyShowIf();
  schedulePreview();
}

function applyShowIf() {
  document.querySelectorAll(".field").forEach(function (n) {
    var key = n.getAttribute("data-key");
    var f = null;
    S.schema.groups.forEach(function (g) {
      g.fields.forEach(function (x) { if (x.key === key) f = x; });
    });
    if (!f) return;
    if (visibleFor(f)) n.classList.remove("hidden");
    else n.classList.add("hidden");
  });
}

/* ------------------------------------------------------------ 预检 */
function schedulePreview() {
  if (S.pvTimer) clearTimeout(S.pvTimer);
  S.pvTimer = setTimeout(doPreview, 350);
}

function doPreview() {
  return api("/api/preview", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(S.params)
  }).then(function (pv) {
    S.lastPv = pv;
    renderPreview(pv);
    return pv;
  });
}

function renderPreview(pv) {
  var msg = $("pf-messages");
  msg.innerHTML = "";
  (pv.errors || []).forEach(function (m) { msg.appendChild(el("div", { class: "msg err", text: "✕ " + m })); });
  (pv.warnings || []).forEach(function (m) { msg.appendChild(el("div", { class: "msg warn", text: "⚠ " + m })); });
  (pv.notes || []).forEach(function (m) { msg.appendChild(el("div", { class: "msg note", text: "ℹ " + m })); });
  if (!(pv.errors || []).length && !(pv.warnings || []).length) {
    msg.appendChild(el("div", { class: "msg ok", text: "✓ 预检通过" }));
  }

  var cards = $("pf-cards");
  cards.innerHTML = "";
  var d = pv.derived || {};
  if (d.grid) {
    card(cards, "流体网格", d.grid.fluid_cells_per_dim + " × " + d.grid.fluid_cells_per_dim,
      d.grid.fluid_cells + " 单元");
    card(cards, "耦合网格", d.grid.coupling_cells_per_dim + " × " + d.grid.coupling_cells_per_dim,
      d.grid.coupling_cells + " 单元");
    card(cards, "输运网格", d.grid.transport_cells_per_dim + " × " + d.grid.transport_cells_per_dim,
      d.grid.transport_cells + " 单元");
  }
  if (d.laser && S.params.laser_on) {
    card(cards, "激光能量", fmt(d.laser.energy_J_used, 4) + " J",
      "估算 " + fmt(d.laser.energy_J_estimated, 4) + " J（" + d.laser.envelope + "）");
    card(cards, "临界密度 n_c", fmt(d.laser.n_c_cm3, 4) + " cm⁻³",
      "λ = " + d.laser.wavelength_um + " µm");
  }
  if (d.units) {
    card(cards, "单位预设", d.units.preset,
      "L₀=" + fmt(d.units.L0_cm, 3) + " cm  t₀=" + fmt(d.units.t0_s, 3) + " s");
    card(cards, "c（代码单位）", fmt(d.units.c_code, 6), "v₀ = " + fmt(d.units.v0_cm_s, 4) + " cm/s");
    card(cards, "stefan（代码单位）", fmt(d.units.stefan_code, 6),
      "R/粒子 = " + fmt(d.units.R_code_per_particle, 6));
  }

  if (d.init_resolution) {
    var ir = d.init_resolution;
    card(cards, "初始场文件", ir.file_nr + " × " + ir.file_nz,
      "单元 " + fmt(ir.file_cell_cm, 3) + " cm" +
      (ir.file_resolves_target ? "（可分辨靶厚）" : "（不可分辨靶厚）"));
    card(cards, "流体网格单元", fmt(ir.fluid_cell_cm, 3) + " cm",
      ir.target_thickness_cm ? "靶厚 " + fmt(ir.target_thickness_cm, 3) + " cm" : "");
  }

  var plots = $("pf-plots");
  plots.innerHTML = "";
  if (pv.init_preview) {
    var ip = pv.init_preview;
    var rho2 = [], T2 = [];
    for (var j = 0; j < ip.nz; j++) {
      rho2.push(ip.rho.slice(j * ip.nr, (j + 1) * ip.nr));
      T2.push(ip.T.slice(j * ip.nr, (j + 1) * ip.nr));
    }
    drawHeatmap(plots, { title: "初始密度 ρ(r,z)", nx: ip.nr, ny: ip.nz, data: rho2,
      log: true, xlabel: "r", ylabel: "z",
      note: "ESTIMATED 预脉冲状态（不模拟液滴成形）" });
    drawHeatmap(plots, { title: "初始温度 T(r,z)", nx: ip.nr, ny: ip.nz, data: T2,
      log: false, xlabel: "r", ylabel: "z",
      note: "64×64 粗网格预览；薄靶在图上看不出，请看下方线剖面" });
  }
  if (pv.init_lines) {
    var il = pv.init_lines;
    drawLines(plots, { title: "轴向线剖面 (r=0)", xlabel: "z [cm]", ylabel: "ρ [g/cm³] / T [eV]",
      logy: true,
      series: [{ xs: il.z.x, ys: il.z.rho, label: "ρ" },
               { xs: il.z.x, ys: il.z.T, label: "T" }],
      note: il.note });
    drawLines(plots, { title: "径向线剖面 (z=靶中心)", xlabel: "r [cm]", ylabel: "ρ [g/cm³] / T [eV]",
      logy: true,
      series: [{ xs: il.r.x, ys: il.r.rho, label: "ρ" },
               { xs: il.r.x, ys: il.r.T, label: "T" }] });
  }
  if (d.groups) {
    var items = [];
    for (var i = 0; i < d.groups.edges_eV.length - 1; i++) {
      items.push({ x0: d.groups.edges_eV[i], x1: d.groups.edges_eV[i + 1], value: 1 });
    }
    drawBars(plots, { title: "频群结构（预览）", items: items, xlabel: "光子能量 eV",
      ylabel: "示意", highlight: d.groups.inband, note: d.groups.note });
  }
  if (d.tau_estimate) {
    var rows = d.tau_estimate.rows.map(function (a) {
      return [a.where + " · " + a.name, fmt(a.kappa_cm2g, 3) + " cm²/g", fmt(a.tau, 3),
              fmt(a.rho_gcm3, 3) + " g/cm³", a.anchor_valid ? "可用" : "不可用"];
    });
    var box = plotBox(plots, "带内光学厚度粗估", "τ = κ·ρ·L");
    box.classList.add("wide");
    table(box, ["位置 · 锚点", "κ", "τ", "ρ", "锚点适用"], rows);
    box.appendChild(el("div", { class: "note", text: d.tau_estimate.note }));
  }

  $("pf-command").textContent = pv.command || "—";

  var cost = $("pf-cost");
  cost.innerHTML = "";
  table(cost, ["参考算例", "自由度", "np", "耗时", "内存"],
    (pv.cost || []).map(function (c) { return [c.name, c.dofs, c.np, c.time, c.mem]; }));

  var btn = $("btn-submit");
  var hint = $("submit-hint");
  var st = S.params.stage;
  if (pv.errors && pv.errors.length) {
    btn.disabled = true; btn.textContent = "存在阻断项";
    hint.textContent = "先解决上面的红色项。";
  } else if (st === "prepulse") {
    btn.disabled = false; btn.textContent = "生成初始状态文件";
    hint.textContent = "预脉冲阶段只生成初始状态文件，不提交计算。";
  } else if (S.params.dry_run) {
    btn.disabled = false; btn.textContent = "生成命令（不提交）";
    hint.textContent = "勾选了「只生成命令与文件，不提交」。";
  } else {
    btn.disabled = false; btn.textContent = "提交计算";
    hint.textContent = "将在 supertang 上用 nohup 提交，日志自动回流。";
  }
}

/* ------------------------------------------------------------ 任务 */
function loadJobs() {
  return api("/api/jobs").then(function (r) {
    var box = $("job-list");
    box.innerHTML = "";
    var jobs = r.jobs || [];
    if (!jobs.length) { box.appendChild(el("div", { class: "meta", text: "还没有任务。" })); return; }
    jobs.forEach(function (j) {
      var row = el("div", { class: "job" }, [
        el("div", { class: "id", text: j.id }),
        el("div", { class: "st " + (j.status || ""), text: j.status || "—" }),
        el("div", { class: "cmd", text: j.command || "" })
      ]);
      row.addEventListener("click", function () { openJob(j.id); });
      box.appendChild(row);
    });
  });
}

function openJob(id) {
  return api("/api/jobs/" + id).then(function (job) {
    if (job.error) return;
    S.job = job;
    S.logOffset = 0;
    $("jobdetail").hidden = false;
    $("jd-log").textContent = "";
    $("jobdetail").scrollIntoView({ behavior: "smooth", block: "start" });
    renderJobMeta();
    if (S.poll) clearInterval(S.poll);
    if (job.status === "running") {
      S.poll = setInterval(function () { pollLog(true); }, 2500);
    } else {
      pollLog(false);
    }
    if (job.status === "done" || job.status === "stopped") loadResults();
  });
}

function renderJobMeta() {
  var j = S.job, m = $("jd-meta");
  m.innerHTML = "";
  var st = $("jd-status");
  st.textContent = j.status || "—";
  st.className = "tag " + (j.status || "");
  m.appendChild(el("div", { html: "ID <code>" + j.id + "</code>" + (j.pid ? "　PID <code>" + j.pid + "</code>" : "") }));
  m.appendChild(el("div", { html: "命令 <code>" + (j.command || "—").replace(/</g, "&lt;") + "</code>" }));
  (j.errors || []).forEach(function (e) { m.appendChild(el("div", { class: "msg err", text: "✕ " + e })); });
  (j.notes || []).forEach(function (e) { m.appendChild(el("div", { class: "msg note", text: "ℹ " + e })); });
  $("btn-stop").disabled = !(j.status === "running" && j.pid);
}

function pollLog(incremental) {
  if (!S.job) return;
  return api("/api/jobs/" + S.job.id + "/log?offset=" + S.logOffset).then(function (r) {
    if (r.error) return;
    if (r.text) {
      $("jd-log").textContent += r.text;
      S.logOffset = r.offset;
      var lg = $("jd-log");
      lg.scrollTop = lg.scrollHeight;
    }
    if (r.status && r.status !== S.job.status) {
      S.job.status = r.status;
      renderJobMeta();
      loadJobs();
      if (r.status !== "running") {
        if (S.poll) { clearInterval(S.poll); S.poll = null; }
        loadResults();
      }
    }
  });
}

function loadResults() {
  if (!S.job) return;
  api("/api/jobs/" + S.job.id + "/files").then(function (r) {
    var box = $("jd-files");
    box.innerHTML = "";
    (r.files || []).forEach(function (f) {
      var a = el("a", { href: "/api/jobs/" + S.job.id + "/file/" + encodeURIComponent(f.name),
        target: "_blank", text: f.name });
      var line = el("div", {}, [a, el("span", { class: "unit", text: "  " + f.size + " B  " + f.mtime })]);
      box.appendChild(line);
    });
    if (!(r.files || []).length) box.appendChild(el("div", { class: "meta", text: "无输出文件。" }));
  });
  api("/api/jobs/" + S.job.id + "/results").then(function (res) {
    if (res.error) return;
    renderResults(res);
  });
}

function renderResults(res) {
  var cards = $("jd-cards");
  cards.innerHTML = "";
  var plots = $("jd-plots");
  plots.innerHTML = "";
  var lg = res.log;
  if (lg) {
    if (lg.setup) card(cards, "算例规模",
      lg.setup.fluid_cells + "² 流体 / " + lg.setup.coupling + "² 耦合",
      "输运 level " + lg.setup.transport_level + "，" + lg.setup.ranks + " rank");
    if (lg.physics) card(cards, "辐射设置", lg.physics.groups + " 群",
      "FC=" + lg.physics.fc + "  辐射压=" + lg.physics.radiation_pressure +
      "  c=" + fmt(lg.physics.c_light, 4));
    if (lg.escape_factor !== undefined) card(cards, "逃逸因子", fmt(lg.escape_factor, 10),
      "光学薄极限 = 1" +
      (lg.escape_power_W !== undefined ? "；" + fmt(lg.escape_power_W, 4) + " W" : ""));
    if (lg.inband_power !== undefined) card(cards, "带内逃逸功率", fmt(lg.inband_power, 6),
      "占总逃逸 " + fmt(lg.inband_fraction, 4) +
      (lg.inband_power_W !== undefined ? "；" + fmt(lg.inband_power_W, 4) + " W" : ""));
    if (lg.ce_absorbed !== undefined) card(cards, "CE（吸收）", fmt(lg.ce_absorbed, 6),
      "带内逃逸能量 / 激光吸收能量");
    if (lg.collector_inband_power_W !== undefined) card(cards, "收集镜带内功率",
      fmt(lg.collector_inband_power_W, 4) + " W",
      "占带内 2π 的 " + fmt(lg.collector_fraction, 4));
    if (lg.laser_E_absorbed_J !== undefined) card(cards, "激光吸收能量",
      fmt(lg.laser_E_absorbed_J, 6) + " J",
      "E_absorbed" + (lg.laser_E_absorbed_grid !== undefined ?
        "；网格总量 " + fmt(lg.laser_E_absorbed_grid, 10) : ""));
    if (lg.laser_tau_max !== undefined) card(cards, "激光 τ_max", fmt(lg.laser_tau_max, 4),
      "达到或超过 n_c 的单元 " + lg.laser_n_critical_cells + " 个");
    // with the laser on, (1) and (3) do not contain the laser input: the driver
    // prints (1') for the identity that does
    if (lg.budget1_laser !== undefined) card(cards, "收支 (1')", fmt(lg.budget1_laser, 3),
      "含激光吸收的流体能量守恒");
    else if (lg.budget1 !== undefined) card(cards, "收支 (1)", fmt(lg.budget1, 3), "流体能量守恒");
    if (lg.budget2 !== undefined) card(cards, "收支 (2)", fmt(lg.budget2, 3), "注入 + 逃逸");
    if (lg.budget3 !== undefined) card(cards, "收支 (3)", fmt(lg.budget3, 3),
      lg.budget1_laser !== undefined ? "流体 + 辐射总能量（含激光输入，未单独扣除）"
                                     : "流体 + 辐射总能量");
    if (lg.exception) cards.appendChild(el("div", { class: "msg err", text: "✕ 求解器异常：" + lg.exception }));
    if (lg.steps && lg.steps.length > 1) {
      drawLines(plots, { title: "累计逃逸能量 vs t", xlabel: "t", ylabel: "escaped_cum",
        series: [{ xs: lg.steps.map(function (s) { return s.t; }),
                   ys: lg.steps.map(function (s) { return s.escaped_cum; }), label: "escaped_cum" }] });
      drawLines(plots, { title: "GMRES 迭代数 vs 步", xlabel: "step", ylabel: "iterations",
        series: [{ xs: lg.steps.map(function (s) { return s.step; }),
                   ys: lg.steps.map(function (s) { return s.gmres; }), label: "GMRES" }],
        note: "反照率接近 1 时迭代数会显著上升（尚无 DSA 加速）。" });
      drawLines(plots, { title: "收支缺陷 vs 步", xlabel: "step", ylabel: "balance_defect",
        series: [{ xs: lg.steps.map(function (s) { return s.step; }),
                   ys: lg.steps.map(function (s) { return s.balance; }), label: "defect" }] });
    }
    if (lg.boundaries && lg.boundaries.length) {
      drawBars(plots, { title: "逐边界逃逸功率", xlabel: "边界 id", ylabel: "power",
        items: lg.boundaries.map(function (b) { return { x0: b.id + 0.1, x1: b.id + 0.9, value: b.power }; }),
        note: "x 轴按对数刻度绘制，仅用于显示。" });
    }
  }
  if (res.groups && res.groups.length) {
    drawBars(plots, { title: "分群逃逸功率", xlabel: "光子能量 eV", ylabel: "escape",
      items: res.groups.map(function (g) { return { x0: g.e_lo, x1: g.e_hi, value: g.power }; }),
      highlight: [S.params.inband_lo_eV, S.params.inband_hi_eV] });
  }
  if (res.hist) {
    var h = res.hist;
    drawHeatmap(plots, { title: "逃逸功率角分布 (φ, μ)", nx: h.nmu, ny: h.nphi,
      data: h.grid[0], xlabel: "μ 分箱", ylabel: "φ 分箱",
      note: "φ、μ 是求解器的角度分箱；换算成物理极角需按求解器约定确认。" });
    var muMid = [], i;
    for (i = 0; i < h.nmu; i++) muMid.push(0.5 * (h.mu_edges[i] + h.mu_edges[i + 1]));
    drawLines(plots, { title: "对 φ 求和后的 μ 分布", xlabel: "μ", ylabel: "power",
      series: [{ xs: muMid, ys: h.by_mu, label: "Σφ" }] });
    var phiMid = [];
    for (i = 0; i < h.nphi; i++) phiMid.push(0.5 * (h.phi_edges[i] + h.phi_edges[i + 1]));
    drawLines(plots, { title: "对 μ 求和后的 φ 分布", xlabel: "φ [rad]", ylabel: "power",
      series: [{ xs: phiMid, ys: h.by_phi, label: "Σμ" }] });
  }
  ["material", "radiation"].forEach(function (key) {
    var f = res[key];
    if (!f) return;
    var cols = key === "material" ? { rho: 4, T: 5, cv: 6 } : { q: 4, u: 5, fr: 6, fz: 7 };
    Object.keys(cols).forEach(function (name) {
      var arr = [];
      for (var j = 0; j < f.n1; j++) {
        var row = [];
        for (var i = 0; i < f.n0; i++) {
          var r = f.rows[j * f.n0 + i];
          row.push(r ? r[cols[name]] : 0);
        }
        arr.push(row);
      }
      drawHeatmap(plots, { title: key + "." + name + "(r,z)", nx: f.n0, ny: f.n1, data: arr,
        xlabel: "r", ylabel: "z", log: (name === "rho") });
    });
  });
}

/* ------------------------------------------------------------ 启动 */
function boot() {
  Promise.all([api("/api/config"), api("/api/schema")]).then(function (r) {
    S.cfg = r[0];
    S.schema = r[1];
    S.params = Object.assign({}, S.schema.defaults);
    $("app-name").textContent = S.cfg.app_name || "EUV-RadHydro 工作台";
    document.title = S.cfg.app_name || document.title;
    $("app-sub").textContent = (S.cfg.subtitle || "") + "　·　远端 " + S.cfg.host + "：" + S.cfg.remote_repo;
    renderForm();
    renderHeader();
    doPreview();
    loadJobs();
    S.listTimer = setInterval(loadJobs, 6000);
  });

  $("btn-preview").addEventListener("click", doPreview);
  $("btn-submit").addEventListener("click", function () {
    api("/api/jobs", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(S.params) }).then(function (job) {
      if (job.error) { alert("提交失败：" + job.error); return; }
      loadJobs();
      openJob(job.id);
    });
  });
  $("btn-refresh").addEventListener("click", function () { pollLog(false); loadResults(); });
  $("btn-stop").addEventListener("click", function () {
    if (!S.job) return;
    if (!confirm("只停止本任务自己的进程（PID " + S.job.pid + "），确认？")) return;
    api("/api/jobs/" + S.job.id + "/stop", { method: "POST" }).then(function (r) {
      S.job.status = "stopped";
      renderJobMeta();
      loadJobs();
    });
  });
}

function renderHeader() {
  var rem = S.cfg.remote || {};
  var pr = $("pill-remote");
  if (rem.reachable) {
    pr.className = "pill ok";
    pr.textContent = "远端 " + (rem.info && rem.info.hostname ? rem.info.hostname : S.cfg.host) + " ✓";
  } else {
    pr.className = "pill err";
    pr.textContent = "远端不可达";
    pr.title = rem.error || "";
  }
  var pl = $("pill-load");
  if (rem.reachable && rem.info && rem.info.load1 !== null && rem.info.load1 !== undefined) {
    var cores = rem.info.cores || 112;
    pl.textContent = "负载 " + rem.info.load1 + " / " + cores;
    pl.className = "pill " + (rem.info.load1 > cores * 0.5 ? "warn" : "ok");
  } else { pl.className = "pill"; pl.textContent = "负载 —"; }
  var caps = S.cfg.capabilities || {};
  var need = ["init", "freeze_hydro", "units", "domain_r", "collector", "material_table", "laser"];
  var have = need.filter(function (k) { return caps[k]; });
  var pc = $("pill-caps");
  pc.textContent = "驱动能力 " + have.length + "/" + need.length;
  pc.className = "pill " + (have.length === need.length ? "ok" : "warn");
  pc.title = need.map(function (k) { return (caps[k] ? "✓ " : "✗ ") + k; }).join("  ");
}

document.addEventListener("DOMContentLoaded", boot);
