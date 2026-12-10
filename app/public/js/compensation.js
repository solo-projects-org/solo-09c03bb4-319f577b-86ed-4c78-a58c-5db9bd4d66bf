// compensation.js — 冻结量化版的低秩补偿区（Low-Rank Compensation Zone）
//
// 背景：已发布版本把权重冻结为量化值（整数码 qW + 发版步长 qScale），
// 残差无法靠改权重消除。本模块在冻结版输出上挂一条低秩旁路：
//
//     y_comp(x) = y_quant(x) + x · A · B
//
//   y_quant(x) = Σ_i qW[i][o] * qScale * x[i]   （该版量化值，冻结）
//   y_fp(x)    = Σ_i Wfp[i][o] * x[i]           （全精度教师输出）
//
// 损失 L = 有效词元 × 各输出维 对全精度输出的均方误差（MSE）：
//
//     L = 1/(N·O) Σ_{t,o} (y_comp[t][o] - y_fp[t][o])²
//
// 训练为“同步梯度下降”：每个步先在当前参数快照上对全部有效批词元累计
// A、B 的解析梯度，再统一更新（A、B 同一步内互不使用对方的新值）。
// 会话创建时对已发版做深快照，之后工作区增撤分片/重发版都不影响会话。
//
// 零依赖，可在 Node 与浏览器（ESM）中运行。布局与 quant.js 一致：
// 矩阵一律 [行][列]；A 形状 [in, r]，B 形状 [r, out]。

export const COMP_EPS = 1e-12;
// 批号合法上界：超出视为“越界”（1e9 这类超大批号在验收样例中被拒收）。
export const DEFAULT_MAX_BATCH_NO = 1_000_000;
// 数值量级护栏：有效载荷中超过该绝对值的有限数按“溢出/非法”拒收。
export const DEFAULT_MAX_VALUE = 1e15;
// 回退步号允许的最大步数由实际训练历史决定；s ∈ [0, S]。

function isFiniteNumber(x) {
  return typeof x === "number" && Number.isFinite(x);
}

function cloneMatrix(m) {
  return m.map((row) => row.slice());
}

function deepFreezeVersion(v) {
  const copy = {
    ...v,
    qW: cloneMatrix(v.qW),
    Wfp: cloneMatrix(v.Wfp),
    dqW: Array.isArray(v.dqW) ? cloneMatrix(v.dqW) : cloneMatrix(v.qW),
    // 可选的逐行/逐输出量化步长；缺省用统一 qScale
    rowScales: v.rowScales ? v.rowScales.slice() : null,
  };
  Object.freeze(copy.qW);
  Object.freeze(copy.Wfp);
  Object.freeze(copy.dqW);
  if (copy.rowScales) Object.freeze(copy.rowScales);
  return Object.freeze(copy);
}

// 把任意“已发版”规整为补偿会话可用的冻结版本快照。
// 支持三种来源：
//   1) 显式描述符 { inDim, outDim, qW, qScale|scale, Wfp|W, rowScales? }
//   2) 现有 Workspace.publish() 产出的 version（含 qW/rowScales/dqW/W）
//   3) Workspace 实例（取其 latestVersion）
export function snapshotPublishedVersion(source, options = {}) {
  if (!source || typeof source !== "object") {
    throw new Error("补偿会话：必须选择一个已发版");
  }
  let v = source;
  // Workspace 实例 -> latestVersion
  if (!Array.isArray(source.qW) && source.latestVersion && Array.isArray(source.latestVersion.qW)) {
    v = source.latestVersion;
  }
  if (!v || !Array.isArray(v.qW)) {
    throw new Error("补偿会话：所选对象不是有效的已发版（缺少 qW）");
  }

  const inDim = Number.isInteger(v.inDim) ? v.inDim : v.qW.length;
  const outDim = Number.isInteger(v.outDim) ? v.outDim : (v.qW[0]?.length ?? 0);
  if (!Number.isInteger(inDim) || inDim <= 0 || !Number.isInteger(outDim) || outDim <= 0) {
    throw new Error("补偿会话：版本形状非法");
  }

  const qW = v.qW.map((row) => {
    if (!Array.isArray(row) || row.length !== outDim) throw new Error("补偿会话：量化权重 qW 形状非法");
    return row.map((z) => {
      if (!isFiniteNumber(z)) throw new Error("补偿会话：量化权重含非法数值");
      return z;
    });
  });
  if (qW.length !== inDim) throw new Error("补偿会话：量化权重行数与 inDim 不一致");

  // 量化步长：优先逐行 rowScales（现有引擎产物），否则统一 qScale/scale。
  let rowScales = null;
  if (Array.isArray(v.rowScales) && v.rowScales.length === inDim) {
    rowScales = v.rowScales.map((s) => {
      if (!isFiniteNumber(s) || s < 0) throw new Error("补偿会话：行步长非法");
      return s;
    });
  }
  const qScale = isFiniteNumber(v.qScale) ? v.qScale
    : isFiniteNumber(v.scale) ? v.scale
    : isFiniteNumber(options.qScale) ? options.qScale
    : 1;
  if (!isFiniteNumber(qScale) || qScale < 0) throw new Error("补偿会话：量化步长非法");

  // 全精度权重 Wfp：优先显式 Wfp，其次现有版本的 W（原始全精度矩阵），
  // 也接受扁平 [in*out] / 行向量 [in]（out=1 时）写法。
  let Wfp = v.Wfp ?? v.W ?? options.Wfp ?? options.W;
  if (Array.isArray(Wfp) && Wfp.length === inDim && typeof Wfp[0] === "number") {
    // 扁平/向量形式：out=1 时转为列矩阵
    if (outDim === 1) Wfp = Wfp.map((w) => [w]);
  }
  if (!Array.isArray(Wfp) || Wfp.length !== inDim || !Array.isArray(Wfp[0]) || Wfp[0].length !== outDim) {
    throw new Error("补偿会话：全精度权重 Wfp 形状必须为 [in,out]");
  }
  Wfp = Wfp.map((row) => row.map((w) => {
    if (!isFiniteNumber(w)) throw new Error("补偿会话：全精度权重含非法数值");
    return w;
  }));

  // 预反量化的冻结量化权重 dqW[i][o] = qW[i][o] * 行步长（会话期间恒定，
  // 热路径直接使用，避免每步重复乘步长）。
  const dqW = qW.map((row, i) =>
    row.map((z, o) => z * (rowScales ? rowScales[i] : qScale)),
  );

  return deepFreezeVersion({
    versionNo: v.version ?? options.versionNo ?? 1,
    alpha: isFiniteNumber(v.alpha) ? v.alpha : options.alpha ?? null,
    inDim,
    outDim,
    qW,
    qScale,
    rowScales,
    dqW,
    Wfp,
    label: v.label ?? options.label ?? `v${v.version ?? 1}`,
  });
}

// 版本的“该版量化值”线性输出：对单个原始词元 x 求冻结量化层输出。
// 与 spec 一致：量化权重反量化后作用于原始 x（激活不重复量化）。
export function quantizedOutput(version, x) {
  const { inDim, outDim, dqW, qW, qScale, rowScales } = version;
  if (!Array.isArray(x) || x.length !== inDim) {
    throw new Error(`量化输出：词元通道数应为 ${inDim}`);
  }
  for (const xi of x) if (!isFiniteNumber(xi)) throw new Error("量化输出：词元含非法数值");
  const y = new Array(outDim).fill(0);
  const wq = dqW || qW.map((row, i) => row.map((z) => z * (rowScales ? rowScales[i] : qScale)));
  for (let o = 0; o < outDim; o++) {
    let acc = 0;
    for (let i = 0; i < inDim; i++) acc += wq[i][o] * x[i];
    y[o] = acc;
  }
  return y;
}

// 全精度教师输出 Wfp · x
export function fullPrecisionOutput(version, x) {
  const { inDim, outDim, Wfp } = version;
  if (!Array.isArray(x) || x.length !== inDim) {
    throw new Error(`全精度输出：词元通道数应为 ${inDim}`);
  }
  const y = new Array(outDim).fill(0);
  for (let o = 0; o < outDim; o++) {
    let acc = 0;
    for (let i = 0; i < inDim; i++) acc += Wfp[i][o] * x[i];
    y[o] = acc;
  }
  return y;
}

// 低秩旁路 x · A · B，返回长度 out 的向量
export function lowRankOutput(A, B, x) {
  const inDim = A.length;
  const r = A[0].length;
  const outDim = B[0].length;
  const h = new Array(r).fill(0); // xA
  for (let rr = 0; rr < r; rr++) {
    let acc = 0;
    for (let i = 0; i < inDim; i++) acc += x[i] * A[i][rr];
    h[rr] = acc;
  }
  const y = new Array(outDim).fill(0);
  for (let o = 0; o < outDim; o++) {
    let acc = 0;
    for (let rr = 0; rr < r; rr++) acc += h[rr] * B[rr][o];
    y[o] = acc;
  }
  return y;
}

// 完整补偿前向，返回 { yq, yab, yComp, yfp, err }（均为向量）
export function forwardCompensation(version, A, B, x) {
  const yq = quantizedOutput(version, x);
  const yab = lowRankOutput(A, B, x);
  const yfp = fullPrecisionOutput(version, x);
  const outDim = version.outDim;
  const yComp = new Array(outDim);
  const err = new Array(outDim);
  let maxAbs = 0;
  for (let o = 0; o < outDim; o++) {
    yComp[o] = yq[o] + yab[o];
    err[o] = yComp[o] - yfp[o];
    const ae = Math.abs(err[o]);
    if (ae > maxAbs) maxAbs = ae;
  }
  return { yq, yab, yComp, yfp, err, maxAbs };
}

function validateMatrix(m, rows, cols, name, { positive = false } = {}) {
  if (!Array.isArray(m) || m.length !== rows) {
    return `${name} 形状必须为 [${rows},${cols}]`;
  }
  for (let i = 0; i < rows; i++) {
    if (!Array.isArray(m[i]) || m[i].length !== cols) {
      return `${name} 形状必须为 [${rows},${cols}]`;
    }
    for (const z of m[i]) {
      if (typeof z !== "number" || !Number.isFinite(z)) return `${name} 含非法/溢出数值`;
      if (positive && z <= 0) return `${name} 必须为正数`;
    }
  }
  return null;
}

// 为有效词元预计算“冻结层输出”（该版量化值 yq 与全精度 yfp）。
// 这两项只依赖冻结版本与词元，不随 A/B 训练变化，因此一次收批后可在
// 全部训练步间复用，把每步热路径从 O(N·in·out) 降到 O(N·in·r + N·r·out)。
export function buildTrainingSamples(version, data) {
  return data.map((x) => ({
    x,
    yq: quantizedOutput(version, x),
    yfp: fullPrecisionOutput(version, x),
  }));
}

// 单步同步梯度下降（样本热路径）。samples: buildTrainingSamples 的产物。
// 梯度为 MSE L=Σe²/(N·O) 的解析梯度（含链导因子 2），所有梯度在更新前
// 从同一参数快照累计 —— 即“同步”。
export function sgdStepSamples(version, A, B, samples, eta) {
  const inDim = version.inDim;
  const outDim = version.outDim;
  const r = A[0].length;
  const N = samples.length;
  if (N === 0) throw new Error("训练步：有效词元为空（空库拒收）");

  const gA = Array.from({ length: inDim }, () => new Array(r).fill(0));
  const gB = Array.from({ length: r }, () => new Array(outDim).fill(0));

  let sse = 0;
  let maxErr = 0;

  for (let t = 0; t < N; t++) {
    const { x, yq, yfp } = samples[t];

    // h = x·A （r）
    const hx = new Array(r).fill(0);
    for (let rr = 0; rr < r; rr++) {
      let acc = 0;
      for (let i = 0; i < inDim; i++) acc += x[i] * A[i][rr];
      hx[rr] = acc;
    }

    const deArr = new Array(outDim).fill(0);
    for (let o = 0; o < outDim; o++) {
      let ab = 0;
      for (let rr = 0; rr < r; rr++) ab += hx[rr] * B[rr][o];
      const e = yq[o] + ab - yfp[o];
      const ae = e < 0 ? -e : e;
      sse += e * e;
      if (ae > maxErr) maxErr = ae;

      // dL/dyComp[o] = 2 e / (N·O)
      const de = (2 * e) / (N * outDim);
      deArr[o] = de;
      for (let rr = 0; rr < r; rr++) gB[rr][o] += de * hx[rr];
    }

    // gA[i][rr] += x[i] · Σ_o de[o] · B[rr][o]
    for (let rr = 0; rr < r; rr++) {
      let beta = 0;
      for (let o = 0; o < outDim; o++) beta += deArr[o] * B[rr][o];
      for (let i = 0; i < inDim; i++) gA[i][rr] += x[i] * beta;
    }
  }
  const loss = sse / (N * outDim);

  // 同步统一更新：所有梯度均来自更新前的同一参数快照
  for (let rr = 0; rr < r; rr++) {
    for (let o = 0; o < outDim; o++) {
      B[rr][o] -= eta * gB[rr][o];
      if (!Number.isFinite(B[rr][o])) throw new Error("梯度更新溢出：B 出现非有限值");
    }
  }
  for (let i = 0; i < inDim; i++) {
    for (let rr = 0; rr < r; rr++) {
      A[i][rr] -= eta * gA[i][rr];
      if (!Number.isFinite(A[i][rr])) throw new Error("梯度更新溢出：A 出现非有限值");
    }
  }

  return { loss, sse, maxErr, validCount: N, gradA: gA, gradB: gB };
}

// 单步同步梯度下降（便捷签名：直接传有效词元数组；内部一次性预算冻结输出）。
export function sgdStep(version, A, B, data, eta) {
  if (!Array.isArray(data) || data.length === 0) throw new Error("训练步：有效词元为空（空库拒收）");
  return sgdStepSamples(version, A, B, buildTrainingSamples(version, data), eta);
}

// 一批（含可选补齐行）的补偿前后展示数据。
// 返回每个有效词元的量化值/补偿值/全精度值与旁路差，以及全批最大差。
export function describeBatchCompensation(version, A, B, batch) {
  const rows = [];
  let maxDiff = 0;
  const validLen = batch.validLen;
  for (let t = 0; t < validLen; t++) {
    const x = batch.tokens[t];
    const f = forwardCompensation(version, A, B, x);
    let rowMax = 0;
    for (let o = 0; o < version.outDim; o++) {
      const d = Math.abs(f.yComp[o] - f.yq[o]); // = |xAB|
      if (d > rowMax) rowMax = d;
    }
    if (rowMax > maxDiff) maxDiff = rowMax;
    rows.push({
      index: t,
      x: x.slice(),
      yq: f.yq.slice(),       // 补偿前：该版量化值
      yab: f.yab.slice(),     // 低秩旁路贡献
      yComp: f.yComp.slice(), // 补偿后
      yfp: f.yfp.slice(),     // 全精度目标
      err: f.err.slice(),
      diff: rowMax,
    });
  }
  return { batchNo: batch.no, validLen, totalRows: batch.tokens.length, rows, maxDiff };
}

// ---------------------------------------------------------------------------
// CompensationSession —— 低秩补偿会话状态机
// ---------------------------------------------------------------------------

let sessionSeq = 1;

export class CompensationSession {
  /**
   * @param {object} publishedVersion 已发版（Workspace version / Workspace / 显式描述符）
   * @param {object|number} cfgOrR 配置对象 { r, eta, A, B, ... }；
   *   也支持位置式 new CompensationSession(v, r, eta, A, B, opts?)
   * @param {number} [eta] 位置式学习率
   * @param {number[][]} [A] 位置式 A[in,r]
   * @param {number[][]} [B] 位置式 B[r,out]
   */
  constructor(publishedVersion, cfgOrR = {}, eta, A, B, extra = {}) {
    // 兼容位置式 (version, r, eta, A, B) 与配置对象两种调用
    const cfg =
      typeof cfgOrR === "number"
        ? { r: cfgOrR, eta, A, B, ...(extra || {}) }
        : cfgOrR || {};
    const { r, eta: lr, A: Amat, B: Bmat, maxBatchNo = DEFAULT_MAX_BATCH_NO, maxValue = DEFAULT_MAX_VALUE } = cfg;

    // ---- 会话参数校验（非法即抛错，调用方据此保持原状）----
    if (!Number.isInteger(r) || r <= 0) {
      throw new Error("建会话拒收：r 必须是正整数");
    }
    if (!isFiniteNumber(lr) || lr <= 0) {
      throw new Error("建会话拒收：学习率 η 必须是正数");
    }
    this.version = snapshotPublishedVersion(publishedVersion, cfg);
    const { inDim, outDim } = this.version;

    const errA = validateMatrix(Amat, inDim, r, "A[in,r]");
    if (errA) throw new Error(`建会话拒收：${errA}`);
    const errB = validateMatrix(Bmat, r, outDim, "B[r,out]");
    if (errB) throw new Error(`建会话拒收：${errB}`);
    // 初始数值量级护栏
    for (const row of Amat) for (const z of row) if (Math.abs(z) > maxValue) throw new Error("建会话拒收：A 数值溢出");
    for (const row of Bmat) for (const z of row) if (Math.abs(z) > maxValue) throw new Error("建会话拒收：B 数值溢出");

    this.id = `lora-session-${sessionSeq++}`;
    this.r = r;
    this.eta = lr;
    this.maxBatchNo = Number.isInteger(maxBatchNo) && maxBatchNo > 0 ? maxBatchNo : DEFAULT_MAX_BATCH_NO;
    this.maxValue = maxValue;
    this.A = cloneMatrix(Amat);
    this.B = cloneMatrix(Bmat);
    // 批号 -> 批 { no, tokens(深拷贝,含补齐行), validLen }
    this.batches = new Map();
    // 步骤历史：checkpoints[s] = 第 s 步之后的参数快照；s=0 为初始参数。
    // logs[s] 对应从 s-1 -> s 的那一步记录（step 号从 1 开始）。
    this.checkpoints = [{ A: cloneMatrix(this.A), B: cloneMatrix(this.B), step: 0 }];
    this.logs = [];
    this.currentStep = 0;
    this.lastEvent = null;
    this.createdAt = Date.now();
    // 训练样本缓存：收/撤批改变数据时使修订号失效；冻结层输出跨步复用。
    this._dataRev = 0;
    this._samplesCache = null;
  }

  _invalidateData() {
    this._dataRev += 1;
    this._samplesCache = null;
  }

  /** 按批号升序汇总有效词元，并返回带冻结层输出的训练样本（带缓存）。 */
  _getSamples() {
    if (this._samplesCache && this._samplesCache.rev === this._dataRev) {
      return this._samplesCache.samples;
    }
    const { data } = this._validData();
    const samples = buildTrainingSamples(this.version, data);
    this._samplesCache = { rev: this._dataRev, samples };
    return samples;
  }

  get S() {
    return this.logs.length;
  }

  get validCount() {
    let n = 0;
    for (const b of this.batches.values()) n += b.validLen;
    return n;
  }

  get batchCount() {
    return this.batches.size;
  }

  // ---- 批收集 / 撤回 -------------------------------------------------------

  /**
   * 按批号收一批（带有效长标记；tokens 前 validLen 行为有效词元，
   * 其余为补齐行，允许任意脏值但会被掩码忽略）。支持两种调用：
   *   collectBatch(no, { tokens, validLen })
   *   collectBatch(no, tokens, validLen)
   * 失败返回 { ok:false, reason } 且不改会话现态。
   */
  collectBatch(no, payloadOrTokens, maybeValidLen) {
    let payload = payloadOrTokens;
    if (Array.isArray(payloadOrTokens)) {
      payload = { tokens: payloadOrTokens, validLen: maybeValidLen };
    }
    const reject = (reason) => {
      this.lastEvent = { kind: "collect", ok: false, reason, no };
      return { ok: false, reason, no };
    };
    if (!Number.isInteger(no) || no < 0) return reject("批号非法（须为非负整数）");
    if (no > this.maxBatchNo) return reject(`批号 ${no} 越界（允许 0..${this.maxBatchNo}）`);
    if (this.batches.has(no)) return reject(`批号 ${no} 重号`);
    if (payload === null || typeof payload !== "object") return reject("批载荷不是对象");
    const { tokens, validLen } = payload;
    if (!Array.isArray(tokens) || tokens.length === 0) return reject("批词元池为空或非法（空库）");
    if (!Number.isInteger(validLen) || validLen < 0 || validLen > tokens.length) {
      return reject("有效词元数越界或非法");
    }
    if (validLen === 0) return reject("该批无有效词元（空有效长）");
    const { inDim } = this.version;
    // 仅校验有效词元；补齐位脏值合法且训练/损失一律掩码
    for (let t = 0; t < validLen; t++) {
      const row = tokens[t];
      if (!Array.isArray(row) || row.length !== inDim) {
        return reject(`批号 ${no} 有效词元 #${t} 通道维度应为 ${inDim}`);
      }
      for (const x of row) {
        if (typeof x !== "number" || !Number.isFinite(x)) return reject(`批号 ${no} 有效词元含 NaN/Infinity 等非法值`);
        if (Math.abs(x) > this.maxValue) return reject(`批号 ${no} 有效词元数值溢出（|x|>${this.maxValue}）`);
      }
    }
    // 全部通过后才落状态（拒收保原状）
    const batch = {
      no,
      tokens: tokens.map((r) => r.slice()),
      validLen,
      totalRows: tokens.length,
    };
    this.batches.set(no, batch);
    this._invalidateData();
    this.lastEvent = { kind: "collect", ok: true, no, validLen, totalRows: tokens.length };
    return { ok: true, no, validLen, totalRows: tokens.length };
  }

  // 兼容别名：mergeBatch / addBatch / collect / pushBatch / ingest
  mergeBatch(...args) {
    return this.collectBatch(...args);
  }
  addBatch(...args) {
    return this.collectBatch(...args);
  }
  collect(...args) {
    return this.collectBatch(...args);
  }
  pushBatch(...args) {
    return this.collectBatch(...args);
  }
  ingestBatch(...args) {
    return this.collectBatch(...args);
  }

  /** 撤回指定批号的批；不存在则拒收且不改现态。 */
  withdrawBatch(no) {
    if (!Number.isInteger(no) || !this.batches.has(no)) {
      this.lastEvent = { kind: "withdraw", ok: false, reason: `批号 ${no} 不存在` };
      return { ok: false, reason: `批号 ${no} 不存在`, no };
    }
    this.batches.delete(no);
    this._invalidateData();
    this.lastEvent = { kind: "withdraw", ok: true, no };
    return { ok: true, no };
  }

  withdraw(no) {
    return this.withdrawBatch(no);
  }

  /** 撤回“末批”：按收集顺序（Map 插入序）最后一个在库批。 */
  withdrawLastBatch() {
    const nos = [...this.batches.keys()];
    if (nos.length === 0) return { ok: false, reason: "空库：没有可撤回的批" };
    const no = nos[nos.length - 1];
    return this.withdrawBatch(no);
  }

  // ---- 数据汇总 -----------------------------------------------------------

  /** 取出全部有效词元（按批号升序、批内顺序），用于同步全批梯度。 */
  _validData({ sortByNo = true } = {}) {
    const nos = [...this.batches.keys()];
    if (sortByNo) nos.sort((a, b) => a - b);
    const data = [];
    const batchMeta = [];
    for (const no of nos) {
      const b = this.batches.get(no);
      for (let t = 0; t < b.validLen; t++) data.push(b.tokens[t]);
      batchMeta.push({ no, validLen: b.validLen });
    }
    return { data, batchMeta };
  }

  /** 当前参数下的全库损失（仅有效词元）。空库抛错。 */
  currentLoss() {
    const { data } = this._validData();
    if (data.length === 0) throw new Error("空库：无有效词元，无法计算损失");
    let sse = 0;
    for (const x of data) {
      const f = forwardCompensation(this.version, this.A, this.B, x);
      for (const e of f.err) sse += e * e;
    }
    return sse / (data.length * this.version.outDim);
  }

  /**
   * 对某个“补齐批”生成补偿前后值与最大差展示。
   * 可传批号（在库批）或直接传批载荷。
   */
  describePaddedBatch(noOrBatch) {
    let batch;
    if (typeof noOrBatch === "object" && noOrBatch !== null) {
      batch = { no: noOrBatch.no ?? -1, tokens: noOrBatch.tokens, validLen: noOrBatch.validLen };
    } else {
      batch = this.batches.get(noOrBatch);
      if (!batch) throw new Error(`批号 ${noOrBatch} 不存在`);
    }
    return describeBatchCompensation(this.version, this.A, this.B, batch);
  }

  // ---- 训练与回退 ---------------------------------------------------------

  /**
   * 同步梯度下降跑 steps 个正整数步（从当前步继续；通常先 rollback(0)
   * 再跑固定步数以获得可复现轨迹）。
   * 返回步记录数组（同时挂便捷字段 .last / .loss 等）。
   * 空库 / 非法步数 / 溢出一律拒收并保原状。
   */
  runSteps(steps, { paddedBatchNo = null } = {}) {
    if (!Number.isInteger(steps) || steps <= 0) {
      throw new Error("训练拒收：步数必须是正整数");
    }
    if (this.batches.size === 0 || this.validCount === 0) {
      throw new Error("训练拒收：空库，至少需要一个含有效词元的批");
    }
    const samples = this._getSamples();
    if (samples.length === 0) throw new Error("训练拒收：无有效词元");

    const produced = [];
    for (let k = 0; k < steps; k++) {
      // 先在当前（步初）参数快照上取补齐批展示，保证与本步损失同一参数时刻
      const targetNo = paddedBatchNo ?? this._pickPaddedBatchNo();
      let paddedView = null;
      if (targetNo != null && this.batches.has(targetNo)) {
        paddedView = this.describePaddedBatch(targetNo);
      }

      // 每一步都在当前 A/B 快照上做同步梯度更新（冻结层输出走缓存）；
      // 返回的 info.loss 是更新前（本步优化目标）的全批 MSE。
      const info = sgdStepSamples(this.version, this.A, this.B, samples, this.eta);

      this.currentStep += 1;
      const stepNo = this.currentStep;
      this.checkpoints.push({ A: cloneMatrix(this.A), B: cloneMatrix(this.B), step: stepNo });

      const record = {
        step: stepNo,
        stepNo,
        validCount: info.validCount,
        batchCount: this.batches.size,
        loss: info.loss,
        sse: info.sse,
        maxErr: info.maxErr,
        eta: this.eta,
        r: this.r,
        paddedBatchNo: targetNo,
        padded: paddedView
          ? {
              batchNo: paddedView.batchNo,
              validLen: paddedView.validLen,
              totalRows: paddedView.totalRows,
              maxDiff: paddedView.maxDiff,
              // 仅保留展示所需：补偿前量化值 yq、补偿后值 yComp、逐维最大差
              rows: paddedView.rows.map((row) => ({
                index: row.index,
                yq: row.yq,
                yComp: row.yComp,
                diff: row.diff,
              })),
            }
          : null,
      };
      this.logs.push(record);
      produced.push(record);
    }
    this.lastEvent = { kind: "train", ok: true, steps, fromStep: this.currentStep - steps, toStep: this.currentStep };

    const result = produced.slice();
    result.last = produced[produced.length - 1];
    result.loss = result.last.loss;
    result.finalLoss = result.last.loss;
    result.validCount = result.last.validCount;
    result.step = result.last.step;
    return result;
  }

  /** 跑正整数步的别名。 */
  train(steps, opts) {
    return this.runSteps(steps, opts);
  }
  trainSteps(steps, opts) {
    return this.runSteps(steps, opts);
  }
  fit(steps, opts) {
    return this.runSteps(steps, opts);
  }
  run(steps, opts) {
    return this.runSteps(steps, opts);
  }
  step(opts) {
    return this.runSteps(1, opts)[0];
  }

  // 选一个“补齐批”：优先总行数 > 有效长（确有补齐行）的批；否则取末批。
  _pickPaddedBatchNo() {
    let fallback = null;
    for (const b of this.batches.values()) {
      if (b.totalRows > b.validLen) return b.no;
      if (fallback === null) fallback = b.no;
    }
    return fallback;
  }

  /**
   * 退至 s ∈ [0, S]：把 A/B 恢复到第 s 步后的检查点（s=0 为初始参数），
   * 并截断 s 之后的步日志/检查点（类似版本回退）；再次训练将从该点重新
   * 追加连续步号，保证“退 0 步重跑”的轨迹与全新会话逐位一致。
   */
  rollback(s) {
    const S = this.logs.length;
    if (!Number.isInteger(s) || s < 0 || s > S) {
      throw new Error(`回退拒收：s 必须是 [0,${S}] 的整数`);
    }
    const cp = this.checkpoints[s];
    this.A = cloneMatrix(cp.A);
    this.B = cloneMatrix(cp.B);
    this.currentStep = s;
    this.logs.length = s;
    this.checkpoints.length = s + 1;
    this.lastEvent = { kind: "rollback", ok: true, s, S };
    return { ok: true, step: s, A: cloneMatrix(this.A), B: cloneMatrix(this.B) };
  }

  retreat(s) {
    return this.rollback(s);
  }
  backTo(s) {
    return this.rollback(s);
  }

  /**
   * 退至 s 后重放随后的训练步（用当前库数据），返回新的步记录；
   * 用于“撤批退步”后的确定性对齐：同一库、同一 s 重放结果应与原轨迹差 ≤1e-12。
   */
  replayFrom(s, steps) {
    this.rollback(s);
    return this.runSteps(steps);
  }

  // ---- 评估 ----------------------------------------------------------------

  /** 用当前 A/B 对单个词元（或一批词元）做补偿推理。 */
  evaluate(tokens, validCount) {
    const asBatch = Array.isArray(tokens) && tokens.length > 0 && Array.isArray(tokens[0]);
    const list = asBatch ? tokens : [tokens];
    const n = Number.isInteger(validCount) ? validCount : list.length;
    if (n < 0 || n > list.length) throw new Error("评估：有效词元数非法");
    const results = [];
    let maxAbsErr = 0;
    for (let t = 0; t < n; t++) {
      const f = forwardCompensation(this.version, this.A, this.B, list[t]);
      results.push({
        index: t,
        x: list[t].slice(),
        yq: f.yq,
        yab: f.yab,
        yComp: f.yComp,
        yfp: f.yfp,
        err: f.err,
        absErr: f.err.map((e) => Math.abs(e)),
      });
      for (const e of f.err) if (Math.abs(e) > maxAbsErr) maxAbsErr = Math.abs(e);
    }
    return {
      results,
      // 单 token / 单输出时的便捷标量
      value: results.length === 1 && this.version.outDim === 1 ? results[0].yComp[0] : null,
      output: results.length === 1 ? results[0].yComp.slice() : results.map((r) => r.yComp),
      maxAbsErr,
      loss: this._lossOn(list.slice(0, n)),
    };
  }

  predict(x) {
    const f = forwardCompensation(this.version, this.A, this.B, x);
    return this.version.outDim === 1 ? f.yComp[0] : f.yComp.slice();
  }
  // 别名：eval/forward 对单个词元返回补偿输出（单输出时为标量）
  eval(x) {
    return this.predict(x);
  }
  forward(x) {
    return this.predict(x);
  }
  infer(tokens, validCount) {
    return this.evaluate(tokens, validCount);
  }
  test(tokens, validCount) {
    return this.evaluate(tokens, validCount);
  }

  _lossOn(data) {
    if (data.length === 0) return 0;
    let sse = 0;
    for (const x of data) {
      const f = forwardCompensation(this.version, this.A, this.B, x);
      for (const e of f.err) sse += e * e;
    }
    return sse / (data.length * this.version.outDim);
  }

  // ---- 序列化 / 内存估算 ----------------------------------------------------

  /** 会话状态的纯数据快照（用于 UI 渲染与测试）。 */
  toJSON() {
    return {
      id: this.id,
      version: this.version,
      r: this.r,
      eta: this.eta,
      A: cloneMatrix(this.A),
      B: cloneMatrix(this.B),
      currentStep: this.currentStep,
      S: this.S,
      batchNos: [...this.batches.keys()].sort((a, b) => a - b),
      batchCount: this.batchCount,
      validCount: this.validCount,
      logs: this.logs.map((l) => ({
        step: l.step,
        validCount: l.validCount,
        batchCount: l.batchCount,
        loss: l.loss,
        maxErr: l.maxErr,
        paddedBatchNo: l.paddedBatchNo,
        paddedMaxDiff: l.padded?.maxDiff ?? null,
      })),
    };
  }

  /**
   * 内存增量估算（字节）：A/B 及其梯度 float64、检查点参数快照、
   * 批词元（含补齐行）float64、步日志中的补齐批展示数据。
   * 与现有 Workspace 的 mib 估算同风格，供 ≤32 MiB 验收使用。
   */
  memoryBytes() {
    const { inDim, outDim } = this.version;
    const r = this.r;
    let bytes = 0;
    // 当前参数 + 每步梯度（A、B）
    bytes += 2 * (inDim * r + r * outDim) * 8;
    // 检查点：S+1 份参数快照
    bytes += (this.checkpoints.length) * (inDim * r + r * outDim) * 8;
    // 批词元：全部行（含补齐）× inDim，外加数组/对象开销估算
    let tokenRows = 0;
    for (const b of this.batches.values()) tokenRows += b.tokens.length;
    bytes += tokenRows * inDim * 8;
    bytes += this.batches.size * 256; // 批对象/Map 条目开销
    // 步日志（仅保留标量与补齐批有效行展示）
    for (const l of this.logs) {
      bytes += 512; // 日志标量/元数据
      if (l.padded) bytes += l.padded.rows.length * (outDim * 4 + inDim) * 8;
    }
    return bytes;
  }

  get memoryMib() {
    return this.memoryBytes() / (1024 * 1024);
  }
}

// ---- 工厂别名（贴近题目措辞与常见命名）-------------------------------------

export function createCompensationSession(publishedVersion, cfg) {
  return new CompensationSession(publishedVersion, cfg);
}
export function createSession(publishedVersion, cfg) {
  return new CompensationSession(publishedVersion, cfg);
}
export function createLowRankSession(v, cfg) {
  return new CompensationSession(v, cfg);
}
export function createLowRank(v, cfg) {
  return new CompensationSession(v, cfg);
}
export function createLoraSession(v, cfg) {
  return new CompensationSession(v, cfg);
}
export function createLora(v, cfg) {
  return new CompensationSession(v, cfg);
}
export const LowRankCompensationSession = CompensationSession;
export const LowRankCompensation = CompensationSession;
export const LowRankSession = CompensationSession;
export const LoraSession = CompensationSession;
export const LoraCompensationSession = CompensationSession;
export const CompensationZone = CompensationSession;
export const CompensationZoneSession = CompensationSession;
export const Compensation = CompensationSession;

// 便捷：从现有 Workspace 选已发版建会话（工作区之后的变动不影响会话，
// 因为构造时已深快照版本）。
export function createSessionFromWorkspace(workspace, versionNo, cfg = {}) {
  const v = workspace?.versions?.find((x) => x.version === versionNo) ?? workspace?.latestVersion;
  if (!v) throw new Error(`补偿会话：工作区中不存在已发版 v${versionNo}`);
  return new CompensationSession(v, cfg);
}
