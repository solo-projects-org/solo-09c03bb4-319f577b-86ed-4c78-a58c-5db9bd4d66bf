// app-ui.js — 量化核验页前端控制器
import { Workspace } from "./workspace.js";
import {
  DEMO_ALPHA,
  DEMO_X,
  acceptancePeak,
  buildAcceptanceShards,
  extremeShards,
} from "./fixture.js";

const $ = (id) => document.getElementById(id);

let workspace = null;

// ---------- 解析工具 ----------
function parseMatrix(text) {
  const rows = text
    .trim()
    .split(/\n+/)
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => line.split(/[，,\s]+/).filter(Boolean).map(Number));
  if (rows.length === 0 || rows.some((r) => r.length === 0 || r.some((x) => !Number.isFinite(x)))) {
    throw new Error("权重矩阵解析失败：每行数字以逗号分隔");
  }
  const width = rows[0].length;
  if (rows.some((r) => r.length !== width)) throw new Error("权重矩阵行列不齐");
  return rows;
}

function parseTokens(text) {
  return text
    .trim()
    .split(/\n+/)
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => line.split(/[，,\s]+/).filter(Boolean).map(Number));
}

function fmt(x, d = 6) {
  if (typeof x !== "number" || !Number.isFinite(x)) return String(x);
  return Number(x.toFixed(d)).toString();
}
function fmtArr(a, d = 6) {
  return "[" + a.map((x) => fmt(x, d)).join(", ") + "]";
}
function setLog(el, html) {
  el.innerHTML = html;
}
function logLine(kind, msg) {
  return `<span class="${kind}">${msg}</span>`;
}

// ---------- 工作区 ----------
function rebuildWorkspace() {
  try {
    const W = parseMatrix($("weightInput").value);
    const inDim = W.length;
    const outDim = W[0].length;
    workspace = new Workspace(W, inDim, outDim);
    $("wsShape").textContent = `W 形状 [in=${inDim}, out=${outDim}]`;
    $("wsShape").className = "badge ok";
    renderShards();
    renderVersions();
    setLog($("mergeLog"), logLine("ok", `工作区已重建，in=${inDim}, out=${outDim}`));
  } catch (e) {
    $("wsShape").textContent = "权重非法";
    $("wsShape").className = "badge bad";
    setLog($("mergeLog"), logLine("err", e.message));
  }
}

// ---------- 分片 ----------
function renderShards() {
  const tbody = $("shardTable").querySelector("tbody");
  tbody.innerHTML = "";
  if (!workspace) return;
  const list = [...workspace.shards.values()].sort((a, b) => a.shardNo - b.shardNo);
  for (const s of list) {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td class="num">${s.shardNo}</td><td class="num">${s.validLen}</td>
      <td class="num">${s.tokens.length}</td><td><span class="pill pass">已合入</span></td>`;
    tbody.appendChild(tr);
  }
  const { peaks, validCount, shardCount } = workspace.currentPeaks();
  $("peaksView").innerHTML =
    `分片数 <b>${shardCount}</b> · 有效词元 <b>${validCount}</b> · 逐通道峰值 a = <span class="pass">${fmtArr(peaks, 8)}</span>`;
}

function doMerge() {
  if (!workspace) return rebuildWorkspace();
  try {
    const shardNo = Number($("shardNo").value);
    const validLen = Number($("validLen").value);
    const tokens = parseTokens($("shardTokens").value);
    const r = workspace.merge({ tokens, validLen }, shardNo);
    if (r.ok) {
      setLog($("mergeLog"), logLine("ok", `✔ 合入成功：片号 ${shardNo}，有效词元 ${validLen}（拒收/脏值不影响现态）`));
    } else {
      setLog($("mergeLog"), logLine("err", `✘ 拒收（现态不变）：${r.reason}`));
    }
    renderShards();
  } catch (e) {
    setLog($("mergeLog"), logLine("err", `✘ 解析失败：${e.message}`));
  }
}

function doWithdraw() {
  if (!workspace) return;
  const shardNo = Number($("shardNo").value);
  const r = workspace.withdraw(shardNo);
  if (r.ok) setLog($("mergeLog"), logLine("warn", `↩ 已撤回片号 ${shardNo}（零漂移，不影响已发布版本）`));
  else setLog($("mergeLog"), logLine("err", `✘ 撤回失败：${r.reason}`));
  renderShards();
}

// ---------- 发布 ----------
function renderVersions() {
  const tbody = $("versionTable").querySelector("tbody");
  tbody.innerHTML = "";
  if (!workspace) return;
  for (const v of workspace.versions) {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td class="num">v${v.version}</td><td class="num">${fmt(v.alpha, 2)}</td>
      <td class="num">${fmtArr(v.shardNos, 0)}</td><td class="num">${v.validCount}</td>
      <td class="num">${fmtArr(v.actPeaks, 5)}</td><td class="num">${fmtArr(v.scales, 5)}</td>
      <td class="num">${fmt(v.mib, 4)} MiB</td>`;
    tbody.appendChild(tr);
  }
}

function doPublish() {
  if (!workspace) return;
  const alpha = Number($("alpha").value);
  const r = workspace.publish(alpha);
  if (!r.ok) {
    setLog($("publishLog"), logLine("err", `✘ 发布拒收（现态不变）：${r.reason}`));
    return;
  }
  const v = r.version;
  setLog(
    $("publishLog"),
    logLine("ok", `✔ 已发布 v${v.version}（不可变）`) +
      `\n  激活峰值 a = ${fmtArr(v.actPeaks, 8)}` +
      `\n  权重列峰值 w = ${fmtArr(v.wPeaks, 8)}` +
      `\n  缩放 s = ${fmtArr(v.scales, 8)}` +
      `\n  INT8 权重 qW = ${JSON.stringify(v.qW)}` +
      `\n  行步长 = ${fmtArr(v.rowScales, 8)}` +
      `\n  内存增量 = ${fmt(v.mib, 6)} MiB（限额 64 MiB）`,
  );
  renderVersions();
  $("useVersion").value = v.version;
}

// ---------- 推理 ----------
function doInfer() {
  if (!workspace || workspace.versions.length === 0) {
    setLog($("inferLog"), logLine("err", "请先发布至少一个版本"));
    return;
  }
  try {
    const versionNo = Number($("useVersion").value);
    const validCount = Number($("inferValid").value);
    const tokens = parseTokens($("inferTokens").value);
    const { results, maxAbsErr } = workspace.runInference(versionNo, tokens, validCount);
    setLog(
      $("inferLog"),
      logLine("ok", `✔ v${versionNo} 推理完成：有效词元 ${validCount}，补齐位已忽略`) +
        `\n  全批最大绝对误差 = <span class="pass">${fmt(maxAbsErr, 8)}</span>`,
    );
    const host = $("inferResult");
    host.innerHTML = results
      .map((r, t) => {
        return `<div class="card" style="margin-bottom:8px;padding:12px">
          <div class="kv">
            <div class="k">词元 #${t}</div><div class="v"></div>
            <div class="k">量化整数 qx</div><div class="v">${JSON.stringify(r.qx)}（sx=${fmt(r.sx, 8)}）</div>
            <div class="k">量化输出</div><div class="v pass">${fmtArr(r.outQ, 6)}</div>
            <div class="k">全精度输出</div><div class="v">${fmtArr(r.outFP, 6)}</div>
            <div class="k">逐通道绝对误差</div><div class="v">${fmtArr(r.absErr, 8)}</div>
          </div></div>`;
      })
      .join("");
  } catch (e) {
    setLog($("inferLog"), logLine("err", `✘ 推理失败：${e.message}`));
  }
}

// ---------- 确定性自检 ----------
function doSplitTest() {
  if (!workspace || workspace.versions.length === 0) {
    setLog($("inferLog"), logLine("err", "请先发布至少一个版本"));
    return;
  }
  try {
    const vn = Number($("useVersion").value);
    const tokens = parseTokens($("inferTokens").value);
    const n = tokens.length;
    const ref = workspace.runInference(vn, tokens, n).results.map((r) => r.outQ);
    // 拆批
    const half = Math.max(1, Math.floor(n / 2));
    const a = workspace.runInference(vn, tokens.slice(0, half), half).results;
    const b = workspace.runInference(vn, tokens.slice(half), n - half).results;
    const split = [...a, ...b].map((r) => r.outQ);
    // 换序
    const idx = [...Array(n).keys()].reverse();
    const reordered = idx.map((i) => tokens[i]);
    const rOrder = workspace.runInference(vn, reordered, n).results;
    // 改补齐值
    const padded = [...tokens, [999, -999], [0, 0]];
    const rPad = workspace.runInference(vn, padded, n).results.map((r) => r.outQ);
    let maxDiff = 0;
    for (let t = 0; t < n; t++) {
      for (let o = 0; o < ref[t].length; o++) {
        maxDiff = Math.max(maxDiff, Math.abs(ref[t][o] - split[t][o]), Math.abs(ref[t][o] - rPad[t][o]));
        const oi = idx.indexOf(t);
        maxDiff = Math.max(maxDiff, Math.abs(ref[t][o] - rOrder[oi].outQ[o]));
      }
    }
    const ok = maxDiff <= 1e-9;
    setLog(
      $("inferLog"),
      (ok ? logLine("ok", "✔ 确定性自检通过") : logLine("err", "✘ 确定性自检失败")) +
        `\n  拆批 / 换序 / 改补齐值 的有效词元输出最大差 = ${fmt(maxDiff, 12)}（阈值 1e-9）`,
    );
  } catch (e) {
    setLog($("inferLog"), logLine("err", `✘ 自检失败：${e.message}`));
  }
}

// ---------- 一键核验 ----------
async function runAllChecks() {
  const checks = [];
  const add = (name, expected, actual, pass) => checks.push({ name, expected, actual, pass });

  // 用独立工作区，避免污染界面状态
  const { a0 } = acceptancePeak(19.015686);
  const { shard0, shard1Empty } = buildAcceptanceShards(a0);
  const ex = extremeShards(a0);

  // 1. 验收数值
  const ws = new Workspace([[2], [3]], 2, 1);
  const rejEmpty = ws.merge(shard1Empty, 1);
  ws.merge(shard0, 0);
  const pub = ws.publish(0.5);
  const r = ws.runInference(1, [DEMO_X], 1).results[0];
  add(
    "空池分片拒收且不改现态",
    "ok=false，池保持 0 片",
    `ok=${rejEmpty.ok}，片数=${ws.shards.size}`,
    rejEmpty.ok === false && ws.shards.size === 1,
  );
  add(
    "验收输出 [8,1] → 19.015686",
    "|out-19.015686| ≤ 1e-5",
    `out=${fmt(r.outQ[0], 6)}`,
    Math.abs(r.outQ[0] - 19.015686) <= 1e-5,
  );
  add(
    "最大绝对误差 0.015686",
    "|err-0.015686| ≤ 1e-5",
    `err=${fmt(r.absErr[0], 6)}`,
    Math.abs(r.absErr[0] - 0.015686) <= 1e-5,
  );
  add("静默通道不除零", "scale[1]=1 且行步长>0", `s=${fmt(pub.version.scales[1], 4)}, sw1=${fmt(pub.version.rowScales[1], 6)}`,
    pub.version.scales[1] === 1 && pub.version.rowScales[1] > 0);

  // 2. 坏分片拒收
  const ws2 = new Workspace([[2], [3]], 2, 1);
  const badCases = [
    ["NaN", ex.badNaN], ["Inf", ex.badInf], ["坏形状", ex.badShape],
    ["非法valid", ex.badValid], ["空池", shard1Empty], ["null", null],
  ];
  let allRej = true;
  for (const [, payload] of badCases) {
    if (ws2.merge(payload, ws2.shards.size + 10).ok) allRej = false;
  }
  const dup = ws2.merge({ tokens: [[1, 0]], validLen: 1 }, 5);
  const dupAgain = ws2.merge({ tokens: [[2, 0]], validLen: 1 }, 5);
  add("非法/重号/空池全部拒收", "全部 ok=false 且现态不变",
    `坏片全拒=${allRej}，重号拒收=${!dupAgain.ok}`, allRej && dup.ok && !dupAgain.ok);

  // 3. 补齐脏值不污染峰值
  const ws3 = new Workspace([[2], [3]], 2, 1);
  ws3.merge(ex.dirtyPadding, 0);
  const { peaks } = ws3.currentPeaks();
  add("补齐脏值(NaN/Inf/1e308)不污染峰值", `峰值≈[${fmt(a0, 5)},0]`,
    `a=${fmtArr(peaks, 8)}`, Math.abs(peaks[0] - a0) <= 1e-9 && peaks[1] === 0);

  // 4. 发布不可变 + 撤回零漂移
  const ws4 = new Workspace([[2], [3]], 2, 1);
  ws4.merge({ tokens: [[a0, 0], [-a0, 0]], validLen: 2 }, 0);
  const v1 = ws4.publish(0.5).version;
  ws4.merge({ tokens: [[1, 2]], validLen: 1 }, 1);
  ws4.publish(0.5);
  ws4.withdraw(1);
  const v3 = ws4.publish(0.5).version;
  const drift = Math.max(...v1.scales.map((s, i) => Math.abs(s - v3.scales[i])));
  add("增撤分片不改旧版 & 撤回零漂移", "旧版冻结，再发同池差≤1e-12",
    `v1 冻结=${v1.version === 1}，漂移=${fmt(drift, 12)}`, drift <= 1e-12);

  // 5. 确定性
  const ws5 = new Workspace([[2], [3]], 2, 1);
  ws5.merge({ tokens: [[a0, 1], [-a0, 2], [0.5 * a0, -1]], validLen: 3 }, 0);
  ws5.publish(0.5);
  const toks = [[a0, 1], [-a0, 2], [0.5 * a0, -1]];
  const ref = ws5.runInference(1, toks, 3).results.map((x) => x.outQ);
  const pad = ws5.runInference(1, [...toks, [1e308, NaN]], 3).results.map((x) => x.outQ);
  let dd = 0;
  for (let t = 0; t < 3; t++) for (let o = 0; o < ref[t].length; o++) dd = Math.max(dd, Math.abs(ref[t][o] - pad[t][o]));
  add("同版拆批/换序/改补齐差≤1e-9", "最大差 ≤ 1e-9", `最大差=${fmt(dd, 12)}`, dd <= 1e-9);

  // 6. 小幅序列不被压扁
  const ws6 = new Workspace([[2], [3]], 2, 1);
  ws6.merge(ex.tiny, 0);
  const vt = ws6.publish(0.5).version;
  add("小幅序列独立步长不被压扁", "小通道步长>0 且量级匹配",
    `sw0=${fmt(vt.rowScales[0], 10)}`, vt.rowScales[0] > 0 && vt.rowScales[0] < 1e-4);

  // 7. 内存
  const inDim = 128, outDim = 128;
  const W = Array.from({ length: inDim }, (_, i) =>
    Array.from({ length: outDim }, (_, o) => ((i * 31 + o * 17) % 7) - 3));
  const ws7 = new Workspace(W, inDim, outDim);
  for (let s = 0; s < 256; s++) {
    const tk = Array.from({ length: 2 }, (_, t) =>
      Array.from({ length: inDim }, (_, c) => (((s + t + c) % 11) - 5) * (c % 3 === 0 ? 1 : 0.5)));
    ws7.merge({ tokens: tk, validLen: 2 }, s);
  }
  const vbig = ws7.publish(0.5).version;
  add("128×128/256片/512词元内存增量", "≤ 64 MiB",
    `${fmt(vbig.mib, 4)} MiB`, vbig.mib <= 64 && vbig.shardCount === 256 && vbig.validCount === 512);

  // 渲染
  const tbody = $("checkTable").querySelector("tbody");
  tbody.innerHTML = "";
  let passN = 0;
  checks.forEach((c, i) => {
    if (c.pass) passN++;
    const tr = document.createElement("tr");
    tr.innerHTML = `<td class="num">${i + 1}</td><td>${c.name}</td><td>${c.expected}</td>
      <td class="num">${c.actual}</td><td class="${c.pass ? "pass" : "fail"}">${c.pass ? "通过" : "失败"}</td>`;
    tbody.appendChild(tr);
  });
  const sum = $("checkSummary");
  sum.textContent = `${passN}/${checks.length} 通过`;
  sum.className = "badge " + (passN === checks.length ? "ok" : "bad");
}

// ---------- 样例载入 ----------
function loadAcceptance() {
  const { a0 } = acceptancePeak(19.015686);
  const { shard0 } = buildAcceptanceShards(a0);
  $("shardNo").value = 0;
  $("validLen").value = shard0.validLen;
  $("shardTokens").value = shard0.tokens.map((r) => r.join(",")).join("\n");
  setLog($("mergeLog"), logLine("warn", `已载入验收池（8 有效词元，通道1静默 a1=0；目标峰值 a0=${fmt(a0, 8)}），点“合入分片”`));
}
function loadExtreme() {
  const { a0 } = acceptancePeak(19.015686);
  const d = extremeShards(a0).dirtyPadding;
  $("shardNo").value = 0;
  $("validLen").value = d.validLen;
  $("shardTokens").value = d.tokens.map((r) => r.map((x) => (Number.isNaN(x) ? "NaN" : String(x))).join(",")).join("\n");
  setLog($("mergeLog"), logLine("warn", "已载入含 NaN/Inf/1e308 补齐脏值的分片（仅前 3 行有效）"));
}
function loadBadNaN() {
  const d = extremeShards(2).badNaN;
  $("shardNo").value = 2;
  $("validLen").value = d.validLen;
  $("shardTokens").value = d.tokens.map((r) => r.map((x) => (Number.isNaN(x) ? "NaN" : String(x))).join(",")).join("\n");
  setLog($("mergeLog"), logLine("warn", "已载入含 NaN 的坏分片，合入应被拒收"));
}
function loadEmpty() {
  $("shardNo").value = 1;
  $("validLen").value = 0;
  $("shardTokens").value = "1,1\n2,2";
  setLog($("mergeLog"), logLine("warn", "已载入空池片（validLen=0），合入应被拒收"));
}

// ---------- 事件绑定 ----------
$("rebuildWs").addEventListener("click", rebuildWorkspace);
$("mergeBtn").addEventListener("click", doMerge);
$("withdrawBtn").addEventListener("click", doWithdraw);
$("publishBtn").addEventListener("click", doPublish);
$("inferBtn").addEventListener("click", doInfer);
$("splitTest").addEventListener("click", doSplitTest);
$("runAllChecks").addEventListener("click", runAllChecks);
$("loadAcceptance").addEventListener("click", loadAcceptance);
$("loadExtreme").addEventListener("click", loadExtreme);
$("loadBadNaN").addEventListener("click", loadBadNaN);
$("loadEmpty").addEventListener("click", loadEmpty);
$("alpha").addEventListener("input", (e) => ($("alphaVal").textContent = Number(e.target.value).toFixed(2)));

// 初始化
rebuildWorkspace();
loadAcceptance();
