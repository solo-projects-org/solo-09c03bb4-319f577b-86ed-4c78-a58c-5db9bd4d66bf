// compensation-fixture.js — 低秩补偿区的验收样例与压力样例构造
//
// 所有数值均来自任务书的验收段（GSB golden trace）：
//   版本：量化码 [[1],[3]] 配全精度 [1,3]，以步长/发版参数 0.5 发版；
//   会话：r=1、η=0.005、A=[[1],[1]]、B=[[0.1]]；
//   收批：[批号,有效长] 紧凑记法对应 批10=词元[10,1]（1 有效）、
//         批8=词元[8,1]（“双”表示对同号批的重复收批，触发重号拒收）、
//         批1e9=批号 1e9（越界拒收）；
//   轨迹：收批后跑 1 步 → 撤末批（批8）→ 退到 0 步 → 再跑 3 步；
//   验收：末步损失 0.000337，测词元 [10,1] 补偿输出 13.024379（≤1e-5）。

import { CompensationSession } from "./compensation.js";

export const GSB_GOLDEN = Object.freeze({
  qW: [
    [1],
    [3],
  ],
  qScale: 0.5,
  Wfp: [
    [1],
    [3],
  ],
  alpha: 0.5,
  inDim: 2,
  outDim: 1,
  r: 1,
  eta: 0.005,
  A: [
    [1],
    [1],
  ],
  B: [[0.1]],
  batches: [
    { no: 10, token: [10, 1], validLen: 1 },
    { no: 8, token: [8, 1], validLen: 1, duplicate: true },
    { no: 1_000_000_000, token: [1e9, 1], validLen: 1 },
  ],
  runOneStepBeforeWithdraw: 1,
  withdraw: "last",
  rollbackTo: 0,
  finalSteps: 3,
  expectedLoss: 0.000337,
  evalToken: [10, 1],
  expectedEval: 13.024379,
  tolEval: 1e-5,
  tolLoss: 1e-6,
});

// 构造任务书验收用的“已发版”冻结描述符（该版量化值=qW*0.5，全精度=[1,3]）。
export function buildGoldenVersion() {
  const g = GSB_GOLDEN;
  return {
    version: 1,
    versionNo: 1,
    label: "GSB 验收版 [[1],[3]]@0.5",
    alpha: g.alpha,
    inDim: g.inDim,
    outDim: g.outDim,
    qW: g.qW.map((r) => r.slice()),
    qScale: g.qScale,
    Wfp: g.Wfp.map((r) => r.slice()),
  };
}

// 构造一个全新的验收会话（参数为任务书给定初值）。
export function buildGoldenSession(options = {}) {
  const g = GSB_GOLDEN;
  return new CompensationSession(buildGoldenVersion(), {
    r: g.r,
    eta: g.eta,
    A: g.A.map((r) => r.slice()),
    B: g.B.map((r) => r.slice()),
    ...options,
  });
}

/**
 * 执行任务书的完整 golden 轨迹（纯会话 API，不改外部状态）。
 * 返回每一步记录、拒收结果、撤回/回退结果与最终验收指标。
 *
 * 注意：批 8 的“双收”按重号处理（第二次 collect 被拒收、现态不变）；
 * 批 1e9 按越界拒收。撤“末批”即撤回在库的批 8，剩批 10；
 * 退 0 步把 A/B 恢复到初始给定值，再同步梯度下降 3 步。
 */
export function runGsbGoldenTrace(session = buildGoldenSession()) {
  const g = GSB_GOLDEN;
  const collectResults = [];

  // 批 10：[10,1]，1 个有效词元
  collectResults.push({
    spec: "[10,1]",
    ...session.collectBatch(10, { tokens: [[10, 1]], validLen: 1 }),
  });

  // 批 8：[8,1] 首次收批成功
  collectResults.push({
    spec: "[8,1]",
    ...session.collectBatch(8, { tokens: [[8, 1]], validLen: 1 }),
  });
  // “双[8,1]”：同号再收一次 → 重号拒收，现态不变
  const dup = session.collectBatch(8, { tokens: [[8, 1]], validLen: 1 });
  collectResults.push({ spec: "双[8,1](重号)", ...dup });

  // [1e9,1]：批号越界/溢出拒收
  const big = session.collectBatch(1_000_000_000, { tokens: [[1e9, 1]], validLen: 1 });
  collectResults.push({ spec: "[1e9,1]", ...big });

  // 收批后先跑 1 步（在 {批10,批8} 上）
  const firstRun = session.runSteps(g.runOneStepBeforeWithdraw);
  const step1 = firstRun[0];

  // 撤末批（收集序最后一个在库批 = 批8）
  const withdrawn = session.withdrawLastBatch();

  // 退到 0 步（恢复初始 A/B）
  const rollback = session.rollback(g.rollbackTo);

  // 再跑 3 步（仅批10 的有效词元 [10,1]）
  const finalRun = session.runSteps(g.finalSteps);
  const finalRecord = finalRun[finalRun.length - 1];

  // 测 [10,1]
  const evalResult = session.evaluate([g.evalToken], 1);

  return {
    session,
    collectResults,
    step1,
    withdrawn,
    rollback,
    finalRun,
    finalRecord,
    loss: finalRecord.loss,
    evalValue: evalResult.value,
    evalResult,
    batchesAfter: [...session.batches.keys()],
    params: { A: session.A.map((r) => r.slice()), B: session.B.map((r) => r.slice()) },
  };
}

// ---------------------------------------------------------------------------
// 压力/规模样例：64×64 版、r=8、64 批、512 有效 + 512 补齐、跑 64 步。
// ---------------------------------------------------------------------------

// 确定性伪随机（LCG），保证每次构造一致且耗时稳定。
function lcg(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

export function buildStressScenario({
  inDim = 64,
  outDim = 64,
  r = 8,
  batchCount = 64,
  validPerBatch = 8, // 64*8 = 512 有效
  padPerBatch = 8, // 64*8 = 512 补齐行
  steps = 64,
  eta = 0.01,
  seed = 20261210,
} = {}) {
  const rand = lcg(seed);
  // 冻结量化码（整数）与统一步长 0.25；全精度权重为其 2 倍量级，制造残差。
  const qW = Array.from({ length: inDim }, (_, i) =>
    Array.from({ length: outDim }, (_, o) => ((i * 31 + o * 17) % 9) - 4),
  );
  const qScale = 0.25;
  const Wfp = qW.map((row) => row.map((z) => z * qScale * 2 + (((z + 3) % 3) - 1) * 0.01));

  const version = {
    version: 1,
    label: `压力版 ${inDim}×${outDim} r=${r}`,
    inDim,
    outDim,
    qW,
    qScale,
    Wfp,
  };

  // A[in,r]、B[r,out] 小初值
  const A = Array.from({ length: inDim }, () =>
    Array.from({ length: r }, () => (rand() - 0.5) * 0.2),
  );
  const B = Array.from({ length: r }, () =>
    Array.from({ length: outDim }, () => (rand() - 0.5) * 0.2),
  );

  const session = new CompensationSession(version, { r, eta, A, B });

  const batches = [];
  let validTotal = 0;
  let padTotal = 0;
  for (let b = 0; b < batchCount; b++) {
    const tokens = [];
    for (let t = 0; t < validPerBatch; t++) {
      const row = Array.from({ length: inDim }, (_, c) => {
        // 结构化但确定性的词元，量级温和，避免梯度爆炸
        const base = (((b * 7 + t * 13 + c * 5) % 11) - 5) * 0.1;
        return base + (rand() - 0.5) * 0.02;
      });
      tokens.push(row);
      validTotal++;
    }
    // 补齐行：含脏值（NaN/Inf/超大）也合法，训练必须掩码忽略
    for (let p = 0; p < padPerBatch; p++) {
      if (p % 3 === 0) tokens.push(Array.from({ length: inDim }, () => NaN));
      else if (p % 3 === 1) tokens.push(Array.from({ length: inDim }, (_, c) => (c % 2 ? Infinity : -Infinity)));
      else tokens.push(Array.from({ length: inDim }, () => 1e308));
      padTotal++;
    }
    const no = b; // 批号 0..63，无重号
    const res = session.collectBatch(no, { tokens, validLen: validPerBatch });
    if (!res.ok) throw new Error(`压力批 ${no} 收批失败：${res.reason}`);
    batches.push({ no, validLen: validPerBatch, totalRows: tokens.length });
  }

  return {
    session,
    version,
    batches,
    steps,
    counts: { batchCount, validTotal, padTotal, totalRows: validTotal + padTotal },
  };
}

// 构造“拆合/乱序/换补齐”确定性核对用的小场景（与引擎不变量配套）。
export function buildDeterminismSession() {
  const version = buildGoldenVersion();
  const session = buildGoldenSession();
  // 一个含 4 个有效词元 + 2 个补齐脏行的批（批号 0）
  session.collectBatch(0, {
    tokens: [
      [10, 1],
      [8, 1],
      [6, 2],
      [4, 3],
      [NaN, NaN],
      [1e308, -1e308],
    ],
    validLen: 4,
  });
  return session;
}

// 场景入口别名（贴近题目措辞与常见命名）。
export const runGoldenTrace = runGsbGoldenTrace;
export const runAcceptanceTrace = runGsbGoldenTrace;
export const runGsbAcceptance = runGsbGoldenTrace;
export const runCompensationAcceptance = runGsbGoldenTrace;
export const buildAcceptanceSession = buildGoldenSession;
export const buildAcceptanceVersion = buildGoldenVersion;
export const GSB_ACCEPTANCE = GSB_GOLDEN;
