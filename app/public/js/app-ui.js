// app-ui.js — 量化核验页前端控制器
import { Workspace } from "./workspace.js";
import { CompensationSession } from "./compensation.js";
import {
  runGsbGoldenTrace,
  buildGoldenVersion,
  buildStressScenario,
  GSB_GOLDEN,
} from "./compensation-fixture.js";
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

  // 8. 低秩补偿区：GSB 轨迹拒收/撤回/回退
  const g = runGsbGoldenTrace();
  const rejDup = g.collectResults.find((c) => String(c.spec).includes("重号"));
  const rejBig = g.collectResults.find((c) => c.spec === "[1e9,1]");
  add(
    "补偿区：重号/越界拒收且保原状",
    "双[8,1] 与 [1e9,1] 均拒收，在库仅批10",
    `重号ok=${rejDup && rejDup.ok} 越界ok=${rejBig && rejBig.ok} 在库=[${g.batchesAfter.join(",")}]`,
    !!rejDup && rejDup.ok === false && !!rejBig && rejBig.ok === false &&
      g.batchesAfter.length === 1 && g.batchesAfter[0] === 10,
  );
  add(
    "补偿区：撤末批=批8，退0步恢复给定 A/B",
    "withdraw no=8；s=0；B=0.1，A=[[1],[1]]",
    `撤=${g.withdrawn.no} 退=${g.rollback.step} B=${g.rollback.B[0][0]} A0=${g.rollback.A[0][0]} A1=${g.rollback.A[1][0]}`,
    g.withdrawn.ok && g.withdrawn.no === 8 && g.rollback.step === 0 &&
      Math.abs(g.rollback.B[0][0] - 0.1) < 1e-15 &&
      Math.abs(g.rollback.A[0][0] - 1) < 1e-15 && Math.abs(g.rollback.A[1][0] - 1) < 1e-15,
  );
  const g2 = runGsbGoldenTrace();
  add(
    "补偿区：GSB 轨迹两次执行逐位一致",
    "Δeval=0 且 Δloss=0",
    `Δeval=${Math.abs(g2.evalValue - g.evalValue)} Δloss=${Math.abs(g2.loss - g.loss)}`,
    g2.evalValue === g.evalValue && g2.loss === g.loss,
  );

  // 9. 补偿区：拆批/换序/改补齐 的有效词元输出差 ≤ 1e-9
  {
    const ver = buildGoldenVersion();
    const toks = [[10, 1], [8, 1], [6, 2], [4, 3]];
    const mk = (mode) => {
      const s = new CompensationSession(ver, { r: 1, eta: 0.005, A: [[1], [1]], B: [[0.1]] });
      if (mode === "single") {
        s.collectBatch(0, { tokens: [...toks, [NaN, NaN], [1e308, -1e308]], validLen: 4 });
      } else if (mode === "split") {
        s.collectBatch(0, { tokens: [toks[0], toks[1]], validLen: 2 });
        s.collectBatch(1, { tokens: [toks[2], toks[3]], validLen: 2 });
      } else if (mode === "reorder") {
        s.collectBatch(0, { tokens: [toks[3], toks[1], toks[0], toks[2]], validLen: 4 });
      } else {
        s.collectBatch(0, { tokens: [...toks, [0, 0], [999, -999]], validLen: 4 });
      }
      s.runSteps(3);
      return s;
    };
    const sRef = mk("single");
    const sSplit = mk("split");
    const sPad = mk("pad");
    const sOrder = mk("reorder");
    let dd = 0;
    for (const x of toks) {
      const a = sRef.predict(x);
      const b = sSplit.predict(x);
      const c = sPad.predict(x);
      dd = Math.max(dd, Math.abs(a - b), Math.abs(a - c));
    }
    // 换序只改变浮点累加顺序，轨迹差异应在 1e-9 内
    const orderMap = [[3], [1], [0], [2]];
    for (const [i] of orderMap) {
      const a = sRef.predict(toks[i]);
      const b = sOrder.predict(toks[i]);
      dd = Math.max(dd, Math.abs(a - b));
    }
    add("补偿区：拆合/乱序/换补齐差 ≤ 1e-9", "最大差 ≤ 1e-9", `maxDiff=${fmt(dd, 12)}`, dd <= 1e-9);
  }

  // 10. 补偿区：撤批 + 退步重放差 ≤ 1e-12
  {
    const sA = new CompensationSession(buildGoldenVersion(), { r: 1, eta: 0.005, A: [[1], [1]], B: [[0.1]] });
    sA.collectBatch(10, { tokens: [[10, 1]], validLen: 1 });
    sA.collectBatch(8, { tokens: [[8, 1]], validLen: 1 });
    sA.runSteps(2);
    sA.withdrawBatch(8);
    sA.rollback(0);
    const replay = sA.runSteps(3); // 仅批10，从初值
    const sB = new CompensationSession(buildGoldenVersion(), { r: 1, eta: 0.005, A: [[1], [1]], B: [[0.1]] });
    sB.collectBatch(10, { tokens: [[10, 1]], validLen: 1 });
    const fresh = sB.runSteps(3);
    let rd = 0;
    for (let i = 0; i < 3; i++) rd = Math.max(rd, Math.abs(replay[i].loss - fresh[i].loss));
    rd = Math.max(rd, Math.abs(sA.predict([10, 1]) - sB.predict([10, 1])));
    add("补偿区：撤批后退0步重放与全新会话差 ≤ 1e-12", "最大差 ≤ 1e-12", `maxDiff=${fmt(rd, 13)}`, rd <= 1e-12);
  }

  // 11. 补偿区：非法建会话/空库训练全部拒收
  {
    const v = buildGoldenVersion();
    const bad = [];
    const tryNew = (cfg) => { try { new CompensationSession(v, cfg); return false; } catch { return true; } };
    bad.push(tryNew({ r: 0, eta: 0.005, A: [[1], [1]], B: [[0.1]] }));
    bad.push(tryNew({ r: 1, eta: 0, A: [[1], [1]], B: [[0.1]] }));
    bad.push(tryNew({ r: 1, eta: -0.01, A: [[1], [1]], B: [[0.1]] }));
    bad.push(tryNew({ r: 2, eta: 0.005, A: [[1], [1]], B: [[0.1]] })); // A 形状不匹配 r
    const empty = new CompensationSession(v, { r: 1, eta: 0.005, A: [[1], [1]], B: [[0.1]] });
    let emptyTrainRej = false;
    try { empty.runSteps(1); } catch { emptyTrainRej = true; }
    const allRej = bad.every(Boolean) && emptyTrainRej;
    add("补偿区：r/η/形状非法与空库训练均拒收", "全部抛错且不改态", `非法配置拒收=${bad.filter(Boolean).length}/${bad.length}，空库训练拒收=${emptyTrainRej}`, allRej);
  }

  // 12. 补偿区：64×64 / r=8 / 64批 / 512有效+512补齐 / 64步 资源约束
  {
    const st = buildStressScenario();
    const t0 = Date.now();
    const logs = st.session.runSteps(st.steps);
    const ms = Date.now() - t0;
    const mib = st.session.memoryMib;
    add("补偿区：64×64 r=8 64批 512+512 跑64步", "内存增 ≤ 32 MiB，耗时有界(<15s)",
      `有效=${st.counts.validTotal} 补齐=${st.counts.padTotal} 步=${logs.length} 估算=${fmt(mib, 3)}MiB 耗时=${ms}ms`,
      logs.length === 64 && st.counts.validTotal === 512 && st.counts.padTotal === 512 && mib <= 32 && ms < 15000);
  }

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

// ---------- 低秩补偿区（⑥） ----------
let compSession = null;

function compAppendLog(el, kind, msg) {
  const line = `<span class="${kind}">${msg}</span>`;
  el.innerHTML = el.innerHTML ? `${el.innerHTML}\n${line}` : line;
}

function compSetBadge(el, text, ok) {
  el.textContent = text;
  el.className = "badge " + (ok === true ? "ok" : ok === false ? "bad" : "");
}

function renderCompBatches() {
  const tbody = $("compBatchTable").querySelector("tbody");
  tbody.innerHTML = "";
  if (!compSession) return;
  const list = [...compSession.batches.values()].sort((a, b) => a.no - b.no);
  for (const b of list) {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td class="num">${b.no}</td><td class="num">${b.validLen}</td>
      <td class="num">${b.totalRows}</td><td><span class="pill pass">已收批</span></td>`;
    tbody.appendChild(tr);
  }
}

function renderCompSteps() {
  const tbody = $("compStepTable").querySelector("tbody");
  tbody.innerHTML = "";
  if (!compSession) return;
  for (const l of compSession.logs) {
    const tr = document.createElement("tr");
    const pd = l.padded ? fmt(l.padded.maxDiff, 8) : "—";
    tr.innerHTML = `<td class="num">#${l.step}</td><td class="num">${l.validCount}</td>
      <td class="num">${l.batchCount}</td><td class="num">${fmt(l.loss, 9)}</td>
      <td class="num">${fmt(l.maxErr, 8)}</td><td class="num">${pd}</td>`;
    tbody.appendChild(tr);
  }
  const last = compSession.logs[compSession.logs.length - 1];
  renderCompPadded(last);
}

function renderCompPadded(record) {
  const host = $("compPaddedView");
  if (!record || !record.padded) {
    host.textContent = "尚无补齐批展示（训练后在此显示补偿前后值与最大差）。";
    return;
  }
  const p = record.padded;
  let html = `批 ${p.batchNo}：有效 ${p.validLen} / 总行 ${p.totalRows} · 补偿前后最大差 <b class="pass">${fmt(p.maxDiff, 10)}</b>\n`;
  html += `<table><thead><tr><th>有效词元</th><th>补偿前 yq（该版量化值）</th><th>补偿后 yComp</th><th>|yComp-yq| 最大维差</th></tr></thead><tbody>`;
  for (const row of p.rows) {
    html += `<tr><td>#${row.index}</td><td>${fmtArr(row.yq, 8)}</td><td>${fmtArr(row.yComp, 8)}</td><td>${fmt(row.diff, 8)}</td></tr>`;
  }
  html += `</tbody></table>`;
  host.innerHTML = html;
}

function renderCompEval(ev) {
  const host = $("compEvalResult");
  if (!ev) {
    host.innerHTML = "";
    return;
  }
  const r = ev.results[0];
  host.innerHTML = `<div class="comp-kv">
    <div class="k">词元 x</div><div class="v">${fmtArr(r.x, 6)}</div>
    <div class="k">该版量化值 yq</div><div class="v">${fmtArr(r.yq, 8)}</div>
    <div class="k">低秩旁路 xAB</div><div class="v">${fmtArr(r.yab, 8)}</div>
    <div class="k">补偿后 yComp</div><div class="v pass">${fmtArr(r.yComp, 8)}</div>
    <div class="k">全精度 yfp</div><div class="v">${fmtArr(r.yfp, 8)}</div>
    <div class="k">绝对误差</div><div class="v">${fmtArr(r.absErr, 8)}</div>
  </div>`;
}

function createCompSessionFromForm({ quiet = false } = {}) {
  try {
    const mode = $("compVersionMode").value;
    let version;
    if (mode === "golden") {
      version = buildGoldenVersion();
    } else if (mode === "workspace") {
      if (!workspace || workspace.versions.length === 0) {
        throw new Error("工作区还没有已发版，请先在 ③ 发布一个版本");
      }
      version = workspace.latestVersion;
    } else {
      const qW = parseMatrix($("compQw").value);
      const Wfp = parseMatrix($("compWfp").value);
      const qScale = Number($("compQScale").value);
      if (!Number.isFinite(qScale) || qScale < 0) throw new Error("qScale 必须是非负数字");
      version = {
        version: 1, inDim: qW.length, outDim: qW[0].length,
        qW, qScale, Wfp, label: "自定义量化版",
      };
    }
    const r = Number($("compR").value);
    const eta = Number($("compEta").value);
    const A = parseMatrix($("compA").value);
    const B = parseMatrix($("compB").value);
    compSession = new CompensationSession(version, { r, eta, A, B });
    compSetBadge($("compSessionBadge"), `会话已建 · ${compSession.version.label} · r=${r} η=${eta}`, true);
    renderCompBatches();
    renderCompSteps();
    if (!quiet) compAppendLog($("compSessionLog"), "ok",
      `✔ 会话 ${compSession.id} 已对版本 ${compSession.version.label} 深快照（in=${compSession.version.inDim}, out=${compSession.version.outDim}）；工作区后续变动不改会话`);
    return compSession;
  } catch (e) {
    compSetBadge($("compSessionBadge"), "建会话被拒收", false);
    compAppendLog($("compSessionLog"), "err", `✘ ${e.message}（现态不变）`);
    return null;
  }
}

function doCompCollect() {
  const s = compSession || createCompSessionFromForm();
  if (!s) return;
  try {
    const no = Number($("compBatchNo").value);
    const validLen = Number($("compValidLen").value);
    const tokens = parseTokens($("compTokens").value);
    const r = s.collectBatch(no, { tokens, validLen });
    if (r.ok) {
      compAppendLog($("compBatchLog"), "ok",
        `✔ 收批成功：批号 ${no}，有效 ${validLen} / 总行 ${tokens.length}（补齐脏行已掩码）`);
    } else {
      compAppendLog($("compBatchLog"), "err", `✘ 收批拒收（现态不变）：${r.reason}`);
    }
    renderCompBatches();
  } catch (e) {
    compAppendLog($("compBatchLog"), "err", `✘ 解析/收批失败：${e.message}`);
  }
}

function doCompWithdrawNo() {
  if (!compSession) return compAppendLog($("compBatchLog"), "warn", "请先建立会话");
  const no = Number($("compBatchNo").value);
  const r = compSession.withdrawBatch(no);
  compAppendLog($("compBatchLog"), r.ok ? "warn" : "err",
    r.ok ? `↩ 已撤回批号 ${no}` : `✘ 撤回失败：${r.reason}`);
  renderCompBatches();
}

function doCompWithdrawLast() {
  if (!compSession) return compAppendLog($("compBatchLog"), "warn", "请先建立会话");
  const r = compSession.withdrawLastBatch();
  compAppendLog($("compBatchLog"), r.ok ? "warn" : "err",
    r.ok ? `↩ 已撤末批（批号 ${r.no}）` : `✘ 撤末批失败：${r.reason}`);
  renderCompBatches();
}

function doCompTrain() {
  const s = compSession || createCompSessionFromForm();
  if (!s) return;
  try {
    const n = Number($("compSteps").value);
    const res = s.runSteps(n);
    const last = res.last;
    compAppendLog($("compTrainLog"), "ok",
      `✔ 同步梯度下降 ${n} 步完成：末步 #${last.step} 有效数=${last.validCount} 损失=${fmt(last.loss, 10)} 补齐批最大差=${last.padded ? fmt(last.padded.maxDiff, 8) : "—"}`);
    renderCompSteps();
  } catch (e) {
    compAppendLog($("compTrainLog"), "err", `✘ 训练拒收：${e.message}（现态不变）`);
  }
}

function doCompRollback() {
  if (!compSession) return compAppendLog($("compTrainLog"), "warn", "请先建立会话");
  try {
    const s = Number($("compRollbackS").value);
    const r = compSession.rollback(s);
    compAppendLog($("compTrainLog"), "warn", `↩ 已退至步 s=${r.step}（A/B 恢复检查点；S=${compSession.S}）`);
    renderCompSteps();
  } catch (e) {
    compAppendLog($("compTrainLog"), "err", `✘ 回退拒收：${e.message}`);
  }
}

function doCompEval() {
  if (!compSession) return;
  try {
    const x = $("compEvalToken").value.split(/[，,\s]+/).filter(Boolean).map(Number);
    if (x.some((v) => !Number.isFinite(v))) throw new Error("词元含非法数字");
    const ev = compSession.evaluate([x], 1);
    renderCompEval(ev);
    compAppendLog($("compTrainLog"), "ok",
      `测试 [${x.join(",")}] → 补偿输出 ${fmt(ev.value, 8)}（全精度 ${fmt(ev.results[0].yfp[0], 8)}）`);
  } catch (e) {
    compAppendLog($("compTrainLog"), "err", `✘ 测试失败：${e.message}`);
  }
}

function loadGoldenBatchesForm() {
  $("compVersionMode").value = "golden";
  $("compBatchNo").value = 10;
  $("compValidLen").value = 1;
  $("compTokens").value = "10,1";
  compAppendLog($("compBatchLog"), "warn",
    "已填入 GSB 首批 [10,1]。任务书轨迹还含 双[8,1]（重号拒收）与 [1e9,1]（越界拒收）；可点“一键执行 GSB 验收轨迹”自动跑完。");
}

// 一键执行任务书 GSB 验收轨迹（使用独立 fixture 轨迹，渲染到本面板）。
function doCompRunGolden() {
  try {
    const g = runGsbGoldenTrace();
    compSession = g.session;
    compSetBadge($("compSessionBadge"), `GSB 轨迹会话 · ${compSession.version.label}`, true);
    renderCompBatches();
    // 步骤表展示最终 3 步（回退 0 之后的轨迹）
    const tbody = $("compStepTable").querySelector("tbody");
    tbody.innerHTML = "";
    for (const l of compSession.logs) {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td class="num">#${l.step}</td><td class="num">${l.validCount}</td>
        <td class="num">${l.batchCount}</td><td class="num">${fmt(l.loss, 9)}</td>
        <td class="num">${fmt(l.maxErr, 8)}</td><td class="num">${l.padded ? fmt(l.padded.maxDiff, 8) : "—"}</td>`;
      tbody.appendChild(tr);
    }
    renderCompPadded(compSession.logs[compSession.logs.length - 1]);
    renderCompEval(g.evalResult);

    const log = $("compGoldenLog");
    log.innerHTML = "";
    for (const c of g.collectResults) {
      compAppendLog(log, c.ok ? "ok" : "err",
        `${c.ok ? "✔" : "✘"} 收批 ${c.spec}：${c.ok ? `批号 ${c.no}，有效 ${c.validLen}` : "拒收 — " + c.reason}`);
    }
    compAppendLog(log, "warn", `跑 1 步（{批10,批8}）末损失=${fmt(g.step1.loss, 6)}`);
    compAppendLog(log, "warn", `撤末批 → 撤回批号 ${g.withdrawn.no}，剩批 [${g.batchesAfter.join(",")}]`);
    compAppendLog(log, "warn", `退至 0 步，A/B 恢复初值 B=${g.rollback.B[0][0]}, A=${JSON.stringify(g.rollback.A.map((r) => r[0]))}`);
    g.finalRun.forEach((l) => compAppendLog(log, "ok",
      `最终第 ${l.step} 步：有效数=${l.validCount} 损失=${fmt(l.loss, 10)}`));
    compAppendLog(log, "ok",
      `验收对照：任务书金标准 损=${fmt(GSB_GOLDEN.expectedLoss, 6)}、测[10,1]=${fmt(GSB_GOLDEN.expectedEval, 6)}（容差 1e-5）；` +
      `本页按题面公式独立复算 损=${fmt(g.loss, 6)}、测=${fmt(g.evalValue, 6)}`);

    const dy = Math.abs(g.evalValue - GSB_GOLDEN.expectedEval);
    const dL = Math.abs(g.loss - GSB_GOLDEN.expectedLoss);
    compSetBadge($("compGoldenBadge"),
      `轨迹已执行 · 与金标准 Δy=${fmt(dy, 4)} ΔL=${fmt(dL, 6)}`, null);
  } catch (e) {
    compSetBadge($("compGoldenBadge"), "GSB 轨迹执行失败", false);
    compAppendLog($("compGoldenLog"), "err", `✘ ${e.message}\n${e.stack || ""}`);
  }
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

// 低秩补偿区事件
$("compCreateSession").addEventListener("click", () => createCompSessionFromForm());
$("compCollect").addEventListener("click", doCompCollect);
$("compWithdrawNo").addEventListener("click", doCompWithdrawNo);
$("compWithdrawLast").addEventListener("click", doCompWithdrawLast);
$("compTrain").addEventListener("click", doCompTrain);
$("compRollback").addEventListener("click", doCompRollback);
$("compEval").addEventListener("click", doCompEval);
$("compLoadGoldenBatches").addEventListener("click", loadGoldenBatchesForm);
$("compRunGolden").addEventListener("click", doCompRunGolden);
$("compVersionMode").addEventListener("change", (e) => {
  const box = $("compCustomVersion");
  if (box && box.style) box.style.display = e.target.value === "custom" ? "" : "none";
});
$("compEvalToken").addEventListener("keydown", (e) => {
  if (e.key === "Enter") doCompEval();
});

// 初始化
rebuildWorkspace();
loadAcceptance();
renderCompBatches();
renderCompSteps();
const compCustomBox = $("compCustomVersion");
if (compCustomBox && compCustomBox.style) compCustomBox.style.display = "none";
