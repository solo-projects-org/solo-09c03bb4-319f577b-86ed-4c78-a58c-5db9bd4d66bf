// test/engine.test.mjs — 量化核验引擎不变量测试（node --test）
import test from "node:test";
import assert from "node:assert/strict";
import {
  roundHalfEven,
  quantizeVector,
  dequantize,
  inferBatch,
  QMAX,
} from "../js/quant.js";
import { Workspace } from "../js/workspace.js";
import {
  DEMO_W,
  DEMO_IN,
  DEMO_OUT,
  DEMO_ALPHA,
  DEMO_X,
  acceptancePeak,
  buildAcceptanceShards,
  extremeShards,
} from "../js/fixture.js";

test("半值取偶：精确 .5 落到偶数，负号正确", () => {
  assert.equal(roundHalfEven(0.5), 0);
  assert.equal(roundHalfEven(1.5), 2);
  assert.equal(roundHalfEven(2.5), 2);
  assert.equal(roundHalfEven(-0.5), 0);
  assert.equal(roundHalfEven(-1.5), -2);
  assert.equal(roundHalfEven(2.4), 2);
  assert.equal(roundHalfEven(2.6), 3);
});

test("向量量化：峰值/127、整数范围 -127..127；零向量取0且步长0（不除零）", () => {
  const { q, scale, peak } = quantizeVector([8, 1]);
  assert.equal(peak, 8);
  assert.ok(Math.abs(scale - 8 / 127) < 1e-15);
  assert.deepEqual(q, [127, 16]);
  for (const qi of q) assert.ok(qi >= -QMAX && qi <= QMAX);
  const z = quantizeVector([0, 0, 0]);
  assert.deepEqual(z.q, [0, 0, 0]);
  assert.equal(z.scale, 0);
  assert.deepEqual(dequantize(z.q, z.scale), [0, 0, 0]);
});

test("反量化闭环与零向量", () => {
  const { q, scale } = quantizeVector([-4, 2, 0, 3.5]);
  const back = dequantize(q, scale);
  for (let i = 0; i < 4; i++) assert.ok(Math.abs(back[i] - [-4, 2, 0, 3.5][i]) <= scale);
});

test("验收样例：[2,3] / valid[8,0] / alpha=.5 / 测[8,1] -> 19.015686, 误差0.015686（≤1e-5）", () => {
  const { a0 } = acceptancePeak(19.015686);
  const { shard0, shard1Empty } = buildAcceptanceShards(a0);
  const ws = new Workspace(DEMO_W, DEMO_IN, DEMO_OUT);

  // 片1 空池应被拒收
  const rej = ws.merge(shard1Empty, 1);
  assert.equal(rej.ok, false);
  assert.equal(ws.shards.size, 0); // 拒收不改现态

  const m = ws.merge(shard0, 0);
  assert.equal(m.ok, true);

  const pub = ws.publish(DEMO_ALPHA);
  assert.equal(pub.ok, true);
  const v = pub.version;
  assert.equal(v.version, 1);

  const r = ws.runInference(1, [DEMO_X], 1);
  const out = r.results[0].outQ[0];
  const fp = r.results[0].outFP[0];
  const err = r.results[0].absErr[0];
  assert.ok(Math.abs(out - 19.015686) <= 1e-5, `out=${out}`);
  assert.ok(Math.abs(err - 0.015686) <= 1e-5, `err=${err}`);
  assert.ok(Math.abs(fp - 19) < 1e-12);
  // 静默通道 a1=0：缩放取1，不产生除零
  assert.equal(v.scales[1], 1);
  assert.ok(Number.isFinite(v.rowScales[1]) && v.rowScales[1] > 0);
});

test("拒收：无有效词元/非法值/坏形状/非法valid/重号，均不改现态", () => {
  const ws = new Workspace(DEMO_W, DEMO_IN, DEMO_OUT);
  const sizeBefore = ws.shards.size;
  const ex = extremeShards(2);
  const bad = [
    [{ tokens: [[1, 2]], validLen: 0 }, 0],
    [ex.badNaN, 1],
    [ex.badInf, 2],
    [ex.badShape, 3],
    [ex.badValid, 4],
    [null, 5],
  ];
  for (const [payload, no] of bad) {
    const r = ws.merge(payload, no);
    assert.equal(r.ok, false, `片号${no} 应拒收`);
  }
  assert.equal(ws.shards.size, sizeBefore);

  // 重号
  const good = { tokens: [[1, 2], [3, 4]], validLen: 2 };
  assert.equal(ws.merge(good, 7).ok, true);
  assert.equal(ws.merge(good, 7).ok, false);
  assert.equal(ws.shards.size, 1);

  // 空池发布拒收
  const ws2 = new Workspace(DEMO_W, DEMO_IN, DEMO_OUT);
  const pub = ws2.publish(0.5);
  assert.equal(pub.ok, false);
  assert.equal(ws2.versions.length, 0);
});

test("发布不可变：增撤分片不改旧版；同池重发得到新版本", () => {
  const ws = new Workspace(DEMO_W, DEMO_IN, DEMO_OUT);
  ws.merge({ tokens: [[2, 0], [-2, 0]], validLen: 2 }, 0);
  const v1 = ws.publish(0.5).version;
  const snap = JSON.parse(JSON.stringify({ qW: v1.qW, scales: v1.scales, peaks: v1.actPeaks }));

  // 合入新分片后再发布
  ws.merge({ tokens: [[1, 3]], validLen: 1 }, 1);
  const v2 = ws.publish(0.5).version;
  assert.notEqual(v1, v2);
  assert.equal(v1.version, 1);
  assert.equal(v2.version, 2);
  assert.deepEqual(v1.qW, snap.qW); // 旧版字节级不变
  assert.deepEqual(v1.scales, snap.scales);
  assert.deepEqual(v1.actPeaks, snap.peaks);

  // 撤回分片不影响已发布版本
  ws.withdraw(1);
  const still = ws.versions.find((x) => x.version === 1);
  assert.deepEqual(still.qW, snap.qW);
});

test("撤回零漂移：撤回到原池状态后发布，量化结果与撤回前同池版本一致（差≤1e-12）", () => {
  const ws = new Workspace(DEMO_W, DEMO_IN, DEMO_OUT);
  ws.merge({ tokens: [[2, 0], [-2, 0], [1, 0]], validLen: 3 }, 0);
  const base = ws.publish(0.5).version;

  ws.merge({ tokens: [[5, 5], [-5, 5]], validLen: 2 }, 1);
  ws.publish(0.5); // v2
  ws.withdraw(1); // 回到仅片0
  const after = ws.publish(0.5).version; // v3 应与 v1 同池等价

  assert.deepEqual(after.qW, base.qW);
  assert.deepEqual(after.rowScales, base.rowScales);
  for (let i = 0; i < base.scales.length; i++) {
    assert.ok(Math.abs(after.scales[i] - base.scales[i]) <= 1e-12);
  }
});

test("确定性：同版拆批、换序、改补齐值，有效词元输出差≤1e-9", () => {
  const ws = new Workspace(DEMO_W, DEMO_IN, DEMO_OUT);
  const { a0 } = acceptancePeak(19.015686);
  ws.merge(
    {
      tokens: [[a0, 1], [-a0, 2], [0.5 * a0, -1], [a0, 3]],
      validLen: 4,
    },
    0,
  );
  ws.publish(0.5);

  const valid = [[a0, 1], [-a0, 2], [0.5 * a0, -1], [a0, 3]];
  const padA = [valid, [[999, -999], [NaN, NaN]]]; // 补齐脏值 A
  const r1 = ws.runInference(1, [...valid, [999, -999], [NaN, NaN]], 4);

  // 拆成两批
  const ra = ws.runInference(1, [valid[0], valid[1]], 2);
  const rb = ws.runInference(1, [valid[2], valid[3]], 2);
  const split = [...ra.results, ...rb.results];

  // 换序
  const order = [valid[3], valid[1], valid[0], valid[2]];
  const rOrder = ws.runInference(1, order, 4);
  const orderIdx = [3, 1, 0, 2];

  // 不同补齐值
  const r2 = ws.runInference(1, [...valid, [0, 0], [1e308, 7]], 4);

  for (let t = 0; t < 4; t++) {
    const ref = r1.results[t].outQ;
    assert.ok(Math.abs(split[t].outQ[0] - ref[0]) <= 1e-9);
    assert.ok(Math.abs(r2.results[t].outQ[0] - ref[0]) <= 1e-9);
    const mapped = rOrder.results[orderIdx.indexOf(t)];
    assert.ok(Math.abs(mapped.outQ[0] - ref[0]) <= 1e-9);
  }
});

test("补齐脏值绝不污染峰值：含 NaN/Inf/1e308 的分片只统计有效词元", () => {
  const ws = new Workspace(DEMO_W, DEMO_IN, DEMO_OUT);
  const ex = extremeShards(2);
  // 含 NaN 补齐但有效词元干净，应合入成功且峰值仅来自有效部分
  const r = ws.merge(ex.dirtyPadding, 0);
  assert.equal(r.ok, true);
  const { peaks } = ws.currentPeaks();
  assert.ok(Math.abs(peaks[0] - 2) < 1e-12, `peaks=${peaks}`);
  assert.equal(peaks[1], 0);
});

test("小幅序列不被压扁：逐输入通道独立步长保留小量级", () => {
  const ws = new Workspace(DEMO_W, DEMO_IN, DEMO_OUT);
  ws.merge(extremeShards(2).tiny, 0);
  const v = ws.publish(0.5).version;
  // 小通道仍获得有限、非零且与其量级匹配的步长
  assert.ok(v.rowScales[0] > 0 && v.rowScales[0] < 1e-4);
  const r = ws.runInference(1, [[1e-6, 0]], 1);
  assert.ok(Number.isFinite(r.results[0].outQ[0]));
});

test("内存增量：128×128 权重、256 片、512 词元场景 ≤ 64 MiB", () => {
  const inDim = 128;
  const outDim = 128;
  const W = Array.from({ length: inDim }, (_, i) =>
    Array.from({ length: outDim }, (_, o) => ((i * 31 + o * 17) % 7) - 3),
  );
  const ws = new Workspace(W, inDim, outDim);
  // 256 片，每片 2 个有效词元（共 512）
  for (let s = 0; s < 256; s++) {
    const tokens = Array.from({ length: 2 }, (_, t) =>
      Array.from({ length: inDim }, (_, c) => (((s + t + c) % 11) - 5) * (c % 3 === 0 ? 1 : 0.5)),
    );
    ws.merge({ tokens, validLen: 2 }, s);
  }
  const pub = ws.publish(0.5);
  assert.equal(pub.ok, true);
  assert.equal(pub.version.shardCount, 256);
  assert.equal(pub.version.validCount, 512);
  assert.ok(pub.version.mib <= 64, `实际增量 ${pub.version.mib} MiB`);
});

test("全静默输入通道不除零，输出有限", () => {
  // 权重第二输入通道非零，但激活该通道恒为 0（静默）
  const ws = new Workspace([[1], [2]], 2, 1);
  ws.merge({ tokens: [[3, 0], [-3, 0]], validLen: 2 }, 0);
  const v = ws.publish(0.5).version;
  assert.equal(v.scales[1], 1); // a=0 -> 缩放取 1
  const r = ws.runInference(1, [[3, 0]], 1);
  assert.ok(Number.isFinite(r.results[0].outQ[0]));
});
