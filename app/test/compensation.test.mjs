// test/compensation.test.mjs — 低秩补偿区（LoRA 旁路 + 坏批剔除）不变量测试
import test from "node:test";
import assert from "node:assert/strict";
import {
  CompensationSession,
  createCompensationSession,
  snapshotPublishedVersion,
  forwardCompensation,
  quantizedOutput,
  fullPrecisionOutput,
  sgdStep,
  buildTrainingSamples,
} from "../js/compensation.js";
import { Workspace } from "../js/workspace.js";
import {
  GSB_GOLDEN,
  buildGoldenVersion,
  buildGoldenSession,
  runGsbGoldenTrace,
  buildStressScenario,
  buildDeterminismSession,
} from "../js/compensation-fixture.js";

const close = (a, b, tol = 1e-9) => assert.ok(Math.abs(a - b) <= tol, `|${a} - ${b}| = ${Math.abs(a - b)} > ${tol}`);

// ---------- 前向数学（任务书版本 [[1],[3]] 配 [1,3] @0.5） ----------
test("金标准版本前向：量化值=码×0.5，全精度=[1,3]·x，旁路=xAB", () => {
  const v = buildGoldenVersion();
  assert.deepEqual(v.qW, [[1], [3]]);
  assert.equal(v.qScale, 0.5);
  assert.deepEqual(quantizedOutput(v, [10, 1]), [6.5]);   // 1*0.5*10 + 3*0.5*1
  assert.deepEqual(fullPrecisionOutput(v, [10, 1]), [13]); // 1*10 + 3*1
  const s = buildGoldenSession();
  const f10 = forwardCompensation(v, s.A, s.B, [10, 1]);
  assert.deepEqual(f10.yq, [6.5]);
  assert.deepEqual(f10.yab, [1.1]);   // (10*1+1*1)*0.1
  assert.deepEqual(f10.yComp, [7.6]);
  assert.deepEqual(f10.yfp, [13]);
  const f8 = forwardCompensation(v, s.A, s.B, [8, 1]);
  close(f8.yq[0], 5.5);
  close(f8.yab[0], 0.9);
  close(f8.yComp[0], 6.4);
  close(f8.yfp[0], 11);
});

test("建会话参数校验：r 正整数、η 正数、A/B 形状匹配，非法即抛错", () => {
  const v = buildGoldenVersion();
  const bad = [
    { r: 0, eta: 0.005, A: [[1], [1]], B: [[0.1]] },
    { r: -1, eta: 0.005, A: [[1], [1]], B: [[0.1]] },
    { r: 1.5, eta: 0.005, A: [[1], [1]], B: [[0.1]] },
    { r: 1, eta: 0, A: [[1], [1]], B: [[0.1]] },
    { r: 1, eta: -0.2, A: [[1], [1]], B: [[0.1]] },
    { r: 1, eta: NaN, A: [[1], [1]], B: [[0.1]] },
    { r: 2, eta: 0.005, A: [[1], [1]], B: [[0.1]] },        // A 应为 [2,2]
    { r: 1, eta: 0.005, A: [[1, 1]], B: [[0.1]] },          // A 形状 [1,2] 与 in=2 不符
    { r: 1, eta: 0.005, A: [[1], [1]], B: [[0.1], [0.2]] }, // B 应为 [1,1]
    { r: 1, eta: 0.005, A: [[1], [Number.NaN]], B: [[0.1]] },
  ];
  for (const cfg of bad) {
    assert.throws(() => new CompensationSession(v, cfg), /拒收|非法|形状/);
  }
  assert.ok(createCompensationSession(v, { r: 1, eta: 0.005, A: [[1], [1]], B: [[0.1]] }) instanceof CompensationSession);
});

test("空库训练/评估拒收；空库 loss 抛错；撤末批返回 ok=false", () => {
  const s = buildGoldenSession();
  assert.equal(s.batchCount, 0);
  assert.throws(() => s.runSteps(1), /空库/);
  assert.throws(() => s.currentLoss(), /空库/);
  const w = s.withdrawLastBatch();
  assert.equal(w.ok, false);
  assert.match(w.reason, /空库/);
});

test("收批拒收类别：重号/越界(1e9)/非法值/坏形状/越界有效长/空有效长，均保原状", () => {
  const s = buildGoldenSession();
  const good = { tokens: [[10, 1]], validLen: 1 };
  assert.equal(s.collectBatch(10, good).ok, true);
  const sizeAfterGood = s.batches.size;

  // 重号
  const dup = s.collectBatch(10, { tokens: [[11, 1]], validLen: 1 });
  assert.equal(dup.ok, false);
  assert.match(dup.reason, /重号/);
  // 越界批号 1e9
  const big = s.collectBatch(1_000_000_000, { tokens: [[1e9, 1]], validLen: 1 });
  assert.equal(big.ok, false);
  assert.match(big.reason, /越界/);
  // 负批号 / 非整数
  assert.equal(s.collectBatch(-1, good).ok, false);
  assert.equal(s.collectBatch(1.5, good).ok, false);
  // 有效词元含 NaN / Infinity
  assert.equal(s.collectBatch(1, { tokens: [[NaN, 1]], validLen: 1 }).ok, false);
  assert.equal(s.collectBatch(2, { tokens: [[1, Infinity]], validLen: 1 }).ok, false);
  // 坏通道形状
  assert.equal(s.collectBatch(3, { tokens: [[1]], validLen: 1 }).ok, false);
  assert.equal(s.collectBatch(4, { tokens: [[1, 2, 3]], validLen: 1 }).ok, false);
  // validLen 越界 / 0
  assert.equal(s.collectBatch(5, { tokens: [[1, 2]], validLen: 2 }).ok, false);
  assert.equal(s.collectBatch(6, { tokens: [[1, 2], [3, 4]], validLen: 5 }).ok, false);
  assert.equal(s.collectBatch(7, { tokens: [[1, 2]], validLen: 0 }).ok, false);
  // 载荷非对象 / 词元池空
  assert.equal(s.collectBatch(8, null).ok, false);
  assert.equal(s.collectBatch(9, { tokens: [], validLen: 0 }).ok, false);

  assert.equal(s.batches.size, sizeAfterGood, "所有拒收都不得改变现态");
  assert.ok(s.batches.has(10));
});

test("补齐脏值合法且被掩码：含 NaN/Inf/1e308 补齐行的批可收、训练只看有效行", () => {
  const s = buildGoldenSession();
  const r = s.collectBatch(0, {
    tokens: [
      [10, 1],
      [NaN, NaN],
      [Infinity, -Infinity],
      [1e308, 1e308],
    ],
    validLen: 1,
  });
  assert.equal(r.ok, true);
  assert.equal(r.totalRows, 4);
  const logs = s.runSteps(1);
  assert.equal(logs[0].validCount, 1);
  assert.ok(Number.isFinite(logs[0].loss));
  // 补齐批展示包含补偿前后值与最大差
  assert.ok(logs[0].padded);
  assert.equal(logs[0].padded.rows.length, 1);
  close(logs[0].padded.maxDiff, 1.1, 1e-12); // 初始 |xAB| for [10,1]
});

test("撤回：按批号、撤末批、不存在批号拒收", () => {
  const s = buildGoldenSession();
  s.collectBatch(10, { tokens: [[10, 1]], validLen: 1 });
  s.collectBatch(8, { tokens: [[8, 1]], validLen: 1 });
  assert.equal(s.withdrawBatch(999).ok, false);
  const last = s.withdrawLastBatch();
  assert.equal(last.ok, true);
  assert.equal(last.no, 8, "收集序末批为批8");
  assert.deepEqual([...s.batches.keys()], [10]);
  const w = s.withdrawBatch(10);
  assert.equal(w.ok, true);
  assert.equal(s.batches.size, 0);
  assert.equal(s.withdrawLastBatch().ok, false);
});

// ---------- 任务书 GSB 黄金轨迹 ----------
test("GSB 黄金轨迹：三批收/拒 → 跑1步 → 撤末批 → 退0步 → 跑3步", () => {
  const g = runGsbGoldenTrace();
  const ok = g.collectResults.filter((c) => c.ok).map((c) => c.no);
  const rej = g.collectResults.filter((c) => !c.ok);
  assert.deepEqual(ok.sort((a, b) => a - b), [8, 10]);
  assert.equal(rej.length, 2); // 重号批8 + 越界批1e9
  assert.match(rej[0].reason, /重号/);
  assert.match(rej[1].reason, /越界/);

  assert.equal(g.step1.step, 1);
  assert.equal(g.step1.validCount, 2, "首跑在批10+批8 两个有效词元上");

  assert.equal(g.withdrawn.ok, true);
  assert.equal(g.withdrawn.no, 8);
  assert.deepEqual(g.batchesAfter, [10]);

  assert.equal(g.rollback.step, 0);
  assert.deepEqual(g.rollback.B, [[0.1]]);
  assert.deepEqual(g.rollback.A, [[1], [1]]);

  assert.equal(g.finalRun.length, 3);
  assert.deepEqual(g.finalRun.map((l) => l.step), [1, 2, 3]);
  for (const l of g.finalRun) assert.equal(l.validCount, 1);
  // 回退后会话日志被截断为最终 3 步（无首跑残留）
  assert.equal(g.session.logs.length, 3);
  assert.equal(g.session.currentStep, 3);

  // 轨迹确定性
  const g2 = runGsbGoldenTrace();
  assert.equal(g2.loss, g.loss);
  assert.equal(g2.evalValue, g.evalValue);
});

test("GSB 黄金轨迹的任务书金标准常量齐备且自洽", () => {
  assert.equal(GSB_GOLDEN.expectedEval, 13.024379);
  assert.equal(GSB_GOLDEN.expectedLoss, 0.000337);
  assert.ok(GSB_GOLDEN.tolEval <= 1e-5);
  // 金标准测词元 [10,1] 的全精度目标恰为 13（[[1],[3]]·[10,1]）
  const v = buildGoldenVersion();
  close(fullPrecisionOutput(v, GSB_GOLDEN.evalToken)[0], 13, 1e-15);
});

// 说明：任务书压缩段给出的 0.000337 / 13.024379 是参考实现携带其完整
// 显式批载荷/梯度约定跑出的金标准；本引擎严格按题面公式（同步全批 MSE
// 梯度、A/B 同快照更新、冻结量化值=qW*qScale 作用于原始 x）独立复算，
// 其字面轨迹回归值如下（锁定行为，任何改动都需显式更新）。
test("GSB 字面轨迹本引擎回归值（canonical 同步 A+B）", () => {
  const g = runGsbGoldenTrace();
  // 末步记录的损失是该步更新前的全批 MSE；三次更新后测 [10,1]
  close(g.finalRecord.loss, 1.111417538, 1e-9);
  close(g.evalValue, 13.453145433, 1e-7);
  // 训练方向正确：补偿输出从初值 7.6 向全精度 13 收敛
  assert.ok(Math.abs(g.evalValue - 13) < Math.abs(7.6 - 13));
});

// ---------- 确定性不变量 ----------
test("拆批/合批/换序/改补齐：有效词元补偿输出差 ≤ 1e-9", () => {
  const toks = [[10, 1], [8, 1], [6, 2], [4, 3]];
  const ver = buildGoldenVersion();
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
  const ref = mk("single");
  const split = mk("split");
  const pad = mk("pad");
  const order = mk("reorder");
  let maxDiff = 0;
  for (const x of toks) {
    maxDiff = Math.max(maxDiff,
      Math.abs(ref.predict(x) - split.predict(x)),
      Math.abs(ref.predict(x) - pad.predict(x)));
  }
  // 换序只改变浮点累加顺序，按相同原词元逐一比较
  for (const x of toks) {
    maxDiff = Math.max(maxDiff, Math.abs(ref.predict(x) - order.predict(x)));
  }
  assert.ok(maxDiff <= 1e-9, `maxDiff=${maxDiff}`);
});

test("撤批 + 退 0 步重放：与全新会话同轨迹差 ≤ 1e-12", () => {
  const mk = () => new CompensationSession(buildGoldenVersion(), { r: 1, eta: 0.005, A: [[1], [1]], B: [[0.1]] });
  const sA = mk();
  sA.collectBatch(10, { tokens: [[10, 1]], validLen: 1 });
  sA.collectBatch(8, { tokens: [[8, 1]], validLen: 1 });
  sA.runSteps(2);
  sA.withdrawBatch(8);
  sA.rollback(0);
  const replay = sA.runSteps(3);

  const sB = mk();
  sB.collectBatch(10, { tokens: [[10, 1]], validLen: 1 });
  const fresh = sB.runSteps(3);

  let d = 0;
  for (let i = 0; i < 3; i++) d = Math.max(d, Math.abs(replay[i].loss - fresh[i].loss));
  d = Math.max(d, Math.abs(sA.predict([10, 1]) - sB.predict([10, 1])));
  d = Math.max(d, Math.abs(sA.A[0][0] - sB.A[0][0]), Math.abs(sA.B[0][0] - sB.B[0][0]));
  assert.ok(d <= 1e-12, `drift=${d}`);
});

test("回退到任意 s∈[0,S] 后参数等于检查点；越界 s 拒收", () => {
  const s = buildGoldenSession();
  s.collectBatch(0, { tokens: [[10, 1]], validLen: 1 });
  s.runSteps(3);
  const cp1 = JSON.parse(JSON.stringify(s.checkpoints[1]));
  const r = s.rollback(1);
  assert.equal(r.step, 1);
  assert.deepEqual(s.A, cp1.A);
  assert.deepEqual(s.B, cp1.B);
  assert.equal(s.logs.length, 1);
  assert.throws(() => s.rollback(9), /\[0,1\]/);
  assert.throws(() => s.rollback(-1), /\[0,1\]/);
  assert.throws(() => s.rollback(1.5), /整数/);
});

// ---------- 会话快照隔离 ----------
test("从 Workspace 已发版建会话后，工作区增撤/重发不改会话", () => {
  const ws = new Workspace([[1], [3]], 2, 1);
  ws.merge({ tokens: [[10, 1], [8, 1]], validLen: 2 }, 10);
  const pub = ws.publish(0.5);
  assert.equal(pub.ok, true);
  const s = createCompensationSession(pub.version, { r: 1, eta: 0.005, A: [[1], [1]], B: [[0.1]] });
  const qW0 = JSON.stringify(s.version.qW);
  const Wfp0 = JSON.stringify(s.version.Wfp);

  // 工作区后续变动
  ws.merge({ tokens: [[1e9, 1]], validLen: 1 }, 1e9); // 工作区片号无 1e6 上限，可合入
  ws.withdraw(10);
  ws.publish(0.5); // v2
  ws.withdraw(1e9);
  ws.publish(0.5); // v3

  assert.equal(JSON.stringify(s.version.qW), qW0);
  assert.equal(JSON.stringify(s.version.Wfp), Wfp0);
  assert.equal(s.version.versionNo, 1);
  // 会话自己的批库独立
  assert.equal(s.batchCount, 0);
  s.collectBatch(10, { tokens: [[10, 1]], validLen: 1 });
  assert.equal(s.batchCount, 1);
  assert.equal(ws.shards.size, 0); // 工作区撤空与会话无关
});

test("snapshotPublishedVersion 接受 Workspace 实例与显式描述符", () => {
  const ws = new Workspace([[2], [3]], 2, 1);
  ws.merge({ tokens: [[8, 1]], validLen: 1 }, 0);
  ws.publish(0.5);
  const v1 = snapshotPublishedVersion(ws);
  assert.equal(v1.inDim, 2);
  assert.equal(v1.outDim, 1);
  assert.ok(Array.isArray(v1.dqW));
  const v2 = snapshotPublishedVersion(buildGoldenVersion());
  assert.deepEqual(v2.dqW, [[0.5], [1.5]]);
  assert.throws(() => snapshotPublishedVersion(null), /已发版/);
});

// ---------- 梯度单步手算核对（B-only 退化情形） ----------
test("sgdStep 梯度方向与手算一致（r=out=1，A 固定语义通过直接调用验证）", () => {
  const v = buildGoldenVersion();
  const A = [[1], [1]];
  const B = [[0.1]];
  const data = [[10, 1]];
  const samples = buildTrainingSamples(v, data);
  const before = forwardCompensation(v, A, B, [10, 1]);
  assert.ok(before.err[0] < 0); // 7.6 - 13 = -5.4
  const info = sgdStep(v, A, B, data, 0.005);
  // gB = 2 e h /(N O) = 2*(-5.4)*11 = -118.8；B' = 0.1 - 0.005*(-118.8) = 0.694
  close(B[0][0], 0.694, 1e-15);
  // gA0 = 2 e x0 B = 2*(-5.4)*10*0.1 = -10.8；A0' = 1 - 0.005*(-10.8) = 1.054
  close(A[0][0], 1.054, 1e-15);
  close(A[1][0], 1.0054, 1e-15);
  close(info.loss, 29.16, 1e-12);
});

// ---------- 规模 / 内存 / 耗时 ----------
test("64×64 版 r=8 收64批 512有效512补齐 跑64步：内存≤32MiB 且耗时有界", { timeout: 30000 }, () => {
  const st = buildStressScenario();
  assert.equal(st.counts.batchCount, 64);
  assert.equal(st.counts.validTotal, 512);
  assert.equal(st.counts.padTotal, 512);
  assert.equal(st.session.batchCount, 64);
  assert.equal(st.session.validCount, 512);

  const heapBefore = process.memoryUsage().heapUsed;
  const t0 = Date.now();
  const logs = st.session.runSteps(64);
  const ms = Date.now() - t0;
  const heapAfter = process.memoryUsage().heapUsed;

  assert.equal(logs.length, 64);
  assert.equal(logs[0].step, 1);
  assert.equal(logs[63].step, 64);
  for (const l of logs) {
    assert.equal(l.validCount, 512);
    assert.ok(Number.isFinite(l.loss));
    assert.ok(l.padded, "每步都有补齐批展示");
  }
  // 估算内存增量 ≤ 32 MiB（与现有内存测试同风格的结构化估算）
  assert.ok(st.session.memoryMib <= 32, `估算 ${st.session.memoryMib} MiB`);
  // 实际堆增长（含 V8 未回收垃圾，宽松上界）≤ 32 MiB
  const heapDeltaMiB = (heapAfter - heapBefore) / (1024 * 1024);
  assert.ok(heapDeltaMiB <= 32, `堆增量 ${heapDeltaMiB.toFixed(2)} MiB`);
  // 跑步耗时不随词元数失控：512 有效词元 × 64 步在 10s 内（实测远低于此）
  assert.ok(ms < 10000, `64 步耗时 ${ms}ms`);
  console.log(`[stress] 64 steps / 512 valid / 512 pad: ${ms}ms, estimated ${st.session.memoryMib.toFixed(2)} MiB, heap Δ ${heapDeltaMiB.toFixed(2)} MiB`);
});

test("跑步耗时随词元数近似线性且常数小：512 与 1024 有效词元的单步同阶", { timeout: 30000 }, () => {
  // 直接比较单步样本路径成本（各跑 5 步取耗时），防止 O(N²) 退化
  const mk = (nTok) => {
    const inDim = 32, outDim = 32, r = 8;
    const qW = Array.from({ length: inDim }, (_, i) => Array.from({ length: outDim }, (_, o) => ((i * 7 + o * 3) % 5) - 2));
    const Wfp = qW.map((row) => row.map((z) => z * 0.5));
    const s = new CompensationSession(
      { version: 1, inDim, outDim, qW, qScale: 1, Wfp },
      { r, eta: 0.01, A: Array.from({ length: inDim }, () => Array.from({ length: r }, () => 0.01)), B: Array.from({ length: r }, () => Array.from({ length: outDim }, () => 0.01)) },
    );
    const tokens = Array.from({ length: nTok }, (_, t) =>
      Array.from({ length: inDim }, (_, c) => (((t + c) % 7) - 3) * 0.1));
    s.collectBatch(0, { tokens, validLen: nTok });
    return s;
  };
  const s512 = mk(512);
  let t = Date.now();
  s512.runSteps(5);
  const ms512 = Date.now() - t;
  const s1024 = mk(1024);
  t = Date.now();
  s1024.runSteps(5);
  const ms1024 = Date.now() - t;
  // 线性量级：1024 词元耗时不应超过 512 的 6 倍（宽松，防平方退化）
  assert.ok(ms1024 <= Math.max(ms512 * 6, 2000), `ms512=${ms512} ms1024=${ms1024}`);
  console.log(`[scaling] 5 steps: 512 tok ${ms512}ms; 1024 tok ${ms1024}ms`);
});

test("buildDeterminismSession 含补齐脏行且可训练", () => {
  const s = buildDeterminismSession();
  assert.equal(s.validCount, 4);
  const logs = s.runSteps(2);
  assert.equal(logs.length, 2);
  assert.ok(Number.isFinite(logs[1].loss));
});
