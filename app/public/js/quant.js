// quant.js — INT8 权激活混批量化核验引擎（无外部依赖，可在浏览器/Node 运行）
// 权重矩阵 W 形状 [in, out]：一行对应一个输入通道，横跨全部输出通道。
// “按行量化”即每个输入通道一行、独立步长（per-input-channel 对称 INT8）。

export const QMAX = 127;
export const QMIN = -127;
export const EPS = 1e-12;

// 半值取偶（banker's rounding / round-half-to-even），正确处理负数与精确 .5
const HALF_EPS = 1e-9;
export function roundHalfEven(v) {
  if (!Number.isFinite(v)) throw new Error("roundHalfEven: 非有限数值");
  const sign = v < 0 ? -1 : 1;
  const av = Math.abs(v);
  const n = Math.floor(av);
  const f = av - n;
  if (f < 0.5 - HALF_EPS) return sign * n;
  if (f > 0.5 + HALF_EPS) return sign * (n + 1);
  // 恰好半值：取最近的偶数
  const r = sign * (n % 2 === 0 ? n : n + 1);
  return r === 0 ? 0 : r; // 归一化 -0
}

function isBadNumber(x) {
  return typeof x !== "number" || !Number.isFinite(x);
}

// 向量对称量化：步长 s = 峰值/127，整数落入 -127..127；零向量取全 0、步长 0（不除零）
export function quantizeVector(vec) {
  let peak = 0;
  for (const x of vec) {
    if (isBadNumber(x)) throw new Error("quantizeVector: 含非法数值");
    const ax = Math.abs(x);
    if (ax > peak) peak = ax;
  }
  if (peak === 0) {
    return { q: new Array(vec.length).fill(0), scale: 0, peak: 0 };
  }
  const scale = peak / QMAX;
  const q = vec.map((x) => {
    let qi = roundHalfEven(x / scale);
    if (qi > QMAX) qi = QMAX;
    if (qi < QMIN) qi = QMIN;
    return qi;
  });
  return { q, scale, peak };
}

export function dequantize(q, scale) {
  return q.map((qi) => qi * scale);
}

// 取有效词元的逐通道峰值（最大绝对值）；无有效词元的通道记为静默（峰值 0）
// tokens: number[token][channel]；validLen: 前 validLen 个词元有效，其余为补齐/掩码
export function channelPeaks(tokens, validLen, channels) {
  const peaks = new Array(channels).fill(0);
  let sawValid = false;
  for (let t = 0; t < validLen; t++) {
    const row = tokens[t];
    for (let c = 0; c < channels; c++) {
      const x = row[c];
      if (isBadNumber(x)) throw new Error("channelPeaks: 含非法数值");
      const ax = Math.abs(x);
      if (ax > peaks[c]) peaks[c] = ax;
    }
    sawValid = true;
  }
  return { peaks, sawValid };
}

// 多个分片按通道合并峰值（只统计各片有效词元）
export function mergePeaks(shards, channels) {
  const peaks = new Array(channels).fill(0);
  let anyValid = false;
  for (const sh of shards) {
    const { peaks: p, sawValid } = channelPeaks(sh.tokens, sh.validLen, channels);
    if (sawValid) anyValid = true;
    for (let c = 0; c < channels; c++) if (p[c] > peaks[c]) peaks[c] = p[c];
  }
  return { peaks, anyValid };
}

// 权重逐输入通道（行）峰值
export function weightRowPeaks(W, inDim, outDim) {
  const w = new Array(inDim).fill(0);
  for (let i = 0; i < inDim; i++) {
    let m = 0;
    for (let o = 0; o < outDim; o++) {
      const x = W[i][o];
      if (isBadNumber(x)) throw new Error("weightRowPeaks: 权重含非法数值");
      const ax = Math.abs(x);
      if (ax > m) m = ax;
    }
    w[i] = m;
  }
  return w;
}

// 选 alpha 生成逐通道缩放：a、w 均为正 -> a^alpha / w^(1-alpha)，否则取 1
export function computeScales(actPeaks, wPeaks, alpha) {
  if (isBadNumber(alpha) || alpha < 0 || alpha > 1) {
    throw new Error("alpha 必须落在 [0,1]");
  }
  const n = actPeaks.length;
  const scales = new Array(n).fill(1);
  for (let c = 0; c < n; c++) {
    const a = actPeaks[c];
    const w = wPeaks[c];
    if (a > 0 && w > 0) {
      scales[c] = Math.pow(a, alpha) / Math.pow(w, 1 - alpha);
    } else {
      scales[c] = 1; // 静默通道或零权重列：不缩放，避免除零
    }
  }
  return scales;
}

// 权重列（输入通道）乘缩放
export function applyScales(W, scales, inDim, outDim) {
  const Wp = [];
  for (let i = 0; i < inDim; i++) {
    const row = new Array(outDim);
    for (let o = 0; o < outDim; o++) row[o] = W[i][o] * scales[i];
    Wp.push(row);
  }
  return Wp;
}

// 缩放后权重按行（输入通道）量化：每行一个步长
export function quantizeWeightsByRow(Wp, inDim, outDim) {
  const qW = [];
  const rowScales = new Array(inDim);
  for (let i = 0; i < inDim; i++) {
    const { q, scale } = quantizeVector(Wp[i].slice(0, outDim));
    qW.push(q);
    rowScales[i] = scale;
  }
  return { qW, rowScales };
}

// 反量化缩放后权重（用于推理）
export function dequantizeWeights(qW, rowScales) {
  return qW.map((row, i) => row.map((qi) => qi * rowScales[i]));
}

// 单个有效词元推理：词元独立向量量化后，乘该版权重
// 返回量化输出、全精度输出（原始 W）、逐输出绝对误差
export function inferToken(version, x) {
  const { dqW, W, inDim, outDim } = version;
  const { q, scale } = quantizeVector(x);
  const dqx = dequantize(q, scale);
  const outQ = new Array(outDim).fill(0);
  const outFP = new Array(outDim).fill(0);
  for (let o = 0; o < outDim; o++) {
    let accQ = 0;
    let accFP = 0;
    for (let i = 0; i < inDim; i++) {
      accQ += dqW[i][o] * dqx[i];
      accFP += W[i][o] * x[i];
    }
    outQ[o] = accQ;
    outFP[o] = accFP;
  }
  const absErr = outQ.map((v, o) => Math.abs(v - outFP[o]));
  return { outQ, outFP, absErr, qx: q, sx: scale };
}

// 变长补齐批推理：只处理有效词元，补齐脏值（任意值）一律忽略
// batch: { tokens, validLens: number[] }（多片拼批，validLens 给每段有效长度）
export function inferBatch(version, tokens, validCount) {
  const results = [];
  for (let t = 0; t < validCount; t++) {
    results.push(inferToken(version, tokens[t]));
  }
  let maxAbsErr = 0;
  for (const r of results) for (const e of r.absErr) if (e > maxAbsErr) maxAbsErr = e;
  return { results, maxAbsErr };
}
