// workspace.js — 带掩码变长激活分片池 + 不可变版本发布状态机
import {
  channelPeaks,
  mergePeaks,
  weightRowPeaks,
  computeScales,
  applyScales,
  quantizeWeightsByRow,
  dequantizeWeights,
  inferBatch,
  EPS,
} from "./quant.js";

let seq = 1;
const nextId = () => `sh-${seq++}`;

export class Workspace {
  constructor(W, inDim, outDim) {
    if (!Array.isArray(W) || W.length !== inDim) {
      throw new Error("工作区初始化：权重形状非法");
    }
    for (const row of W) {
      if (!Array.isArray(row) || row.length !== outDim) {
        throw new Error("工作区初始化：权重形状非法");
      }
      for (const x of row) {
        if (typeof x !== "number" || !Number.isFinite(x)) {
          throw new Error("工作区初始化：权重含非法数值");
        }
      }
    }
    this.W = W.map((r) => r.slice()); // 无偏置、深拷贝
    this.inDim = inDim;
    this.outDim = outDim;
    this.shards = new Map(); // id -> { id, shardNo, tokens, validLen, channels }
    this.versions = []; // 已发布不可变版本
    this.lastEvent = null; // 供 UI 展示最近一次操作结果
  }

  // 校验单个分片载荷；失败返回 {ok:false,reason}（调用方据此不改现态）
  _validateShard(payload, { shardNo }) {
    if (typeof shardNo !== "number" || !Number.isInteger(shardNo) || shardNo < 0) {
      return { ok: false, reason: "片号非法" };
    }
    if (this.shards.has(shardNo)) {
      return { ok: false, reason: `片号 ${shardNo} 重号` };
    }
    if (payload === null || typeof payload !== "object") {
      return { ok: false, reason: "分片载荷不是对象" };
    }
    const { tokens, validLen } = payload;
    if (!Array.isArray(tokens) || tokens.length === 0) {
      return { ok: false, reason: "分片词元池为空或非法" };
    }
    if (!Number.isInteger(validLen) || validLen < 0 || validLen > tokens.length) {
      return { ok: false, reason: "有效词元数非法" };
    }
    if (validLen === 0) {
      return { ok: false, reason: "分片无有效词元" };
    }
    // 仅校验有效词元；补齐位（t>=validLen）的 NaN/Inf/超大值属于要掩码的脏值，跳过
    for (let t = 0; t < validLen; t++) {
      const row = tokens[t];
      if (!Array.isArray(row) || row.length !== this.inDim) {
        return { ok: false, reason: "有效词元通道维度与权重输入维不一致" };
      }
      for (const x of row) {
        if (typeof x !== "number" || !Number.isFinite(x)) {
          return { ok: false, reason: "有效词元含 NaN/Infinity 等非法值" };
        }
      }
    }
    return { ok: true, tokens: tokens.map((r) => r.slice()), validLen };
  }

  // 合入带掩码变长激活分片（按片号）；拒收不改现态
  merge(payload, shardNo) {
    const res = this._validateShard(payload, { shardNo });
    if (!res.ok) {
      this.lastEvent = { kind: "merge", ok: false, reason: res.reason, shardNo };
      return { ok: false, reason: res.reason };
    }
    const id = nextId();
    this.shards.set(shardNo, {
      id,
      shardNo,
      tokens: res.tokens,
      validLen: res.validLen,
      channels: this.inDim,
    });
    this.lastEvent = { kind: "merge", ok: true, shardNo, id };
    return { ok: true, id, shardNo };
  }

  // 撤回分片（按片号）
  withdraw(shardNo) {
    if (!Number.isInteger(shardNo) || !this.shards.has(shardNo)) {
      this.lastEvent = { kind: "withdraw", ok: false, reason: "片号不存在", shardNo };
      return { ok: false, reason: "片号不存在" };
    }
    this.shards.delete(shardNo);
    this.lastEvent = { kind: "withdraw", ok: true, shardNo };
    return { ok: true, shardNo };
  }

  // 当前池逐通道峰值与有效词元总数
  currentPeaks() {
    const list = [...this.shards.values()];
    const { peaks, anyValid } = mergePeaks(list, this.inDim);
    const validCount = list.reduce((n, s) => n + s.validLen, 0);
    return { peaks, anyValid, validCount, shardCount: list.length };
  }

  // 发布不可变版本：空池/无有效词元 -> 拒收不改现态
  publish(alpha) {
    const { peaks, anyValid, validCount, shardCount } = this.currentPeaks();
    if (this.shards.size === 0 || !anyValid || validCount === 0) {
      this.lastEvent = { kind: "publish", ok: false, reason: "无有效词元或空池，拒收" };
      return { ok: false, reason: "无有效词元或空池，拒收" };
    }
    const wPeaks = weightRowPeaks(this.W, this.inDim, this.outDim);
    const scales = computeScales(peaks, wPeaks, alpha);
    const Wp = applyScales(this.W, scales, this.inDim, this.outDim);
    const { qW, rowScales } = quantizeWeightsByRow(Wp, this.inDim, this.outDim);
    const dqW = dequantizeWeights(qW, rowScales);

    // 内存增量估算（字节）：量化权重 int8 + 每行 float64 步长 + 快照元数据
    const bytes =
      this.inDim * this.outDim * 1 + // INT8 权重
      this.inDim * 8 + // 行步长 float64
      this.inDim * 8 + // 缩放因子快照
      this.inDim * 8; // 激活峰值快照
    const mib = bytes / (1024 * 1024);

    const version = {
      version: this.versions.length + 1,
      alpha,
      actPeaks: peaks.slice(),
      wPeaks: wPeaks.slice(),
      scales: scales.slice(),
      scaledW: Wp.map((r) => r.slice()),
      qW: qW.map((r) => r.slice()),
      rowScales: rowScales.slice(),
      dqW: dqW.map((r) => r.slice()),
      W: this.W.map((r) => r.slice()),
      inDim: this.inDim,
      outDim: this.outDim,
      shardNos: [...this.shards.keys()].sort((a, b) => a - b),
      shardCount,
      validCount,
      bytes,
      mib,
    };
    Object.freeze(version);
    this.versions.push(version);
    this.lastEvent = { kind: "publish", ok: true, version: version.version };
    return { ok: true, version };
  }

  // 用指定版本对变长补齐批推理
  runInference(versionNo, tokens, validCount) {
    const v = this.versions.find((x) => x.version === versionNo);
    if (!v) throw new Error(`版本 ${versionNo} 不存在`);
    if (!Number.isInteger(validCount) || validCount < 0 || validCount > tokens.length) {
      throw new Error("有效词元数非法");
    }
    for (const row of tokens) {
      if (!Array.isArray(row) || row.length !== this.inDim) {
        throw new Error("推理词元维度非法");
      }
    }
    return inferBatch(v, tokens, validCount);
  }

  get latestVersion() {
    return this.versions[this.versions.length - 1] || null;
  }
}
