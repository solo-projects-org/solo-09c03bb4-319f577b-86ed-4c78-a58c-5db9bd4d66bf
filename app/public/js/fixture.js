// fixture.js — 验收样例与极端样例构造
import { roundHalfEven } from "./quant.js";

// 引擎采用 W[in][out] 布局：每行一个输入通道、横跨全部输出通道，
// 以便“按行（输入通道）”做独立步长量化。题目线性层 y=[2,3]·x（单输出）
// 在该布局下即列向量 [[2],[3]]（inDim=2, outDim=1）。
export const DEMO_W = [[2], [3]];
export const DEMO_IN = 2;
export const DEMO_OUT = 1;
export const DEMO_ALPHA = 0.5;
export const DEMO_X = [8, 1];

// 反求：valid=[8,0]（片0 八个有效词元，片1 空池被拒），a1=0（通道1静默）
// 权重逐输入通道量化饱和 qw=127；激活 [8,1] 行量化 qx=[127,16]，sx=8/127
// out = ws0*8 + 3*16*8/127；令 out=19.015686 -> ws0 -> a0 = ws0^2/2
export function acceptancePeak(target = 19.015686) {
  const sx = 8 / 127;
  const termSilent = 3 * 16 * sx; // 静默通道（缩放取1）贡献
  const ws0 = (target - termSilent) / 8;
  const a0 = (ws0 * ws0) / 2;
  return { a0, ws0 };
}

// 构造两个分片：片0 八个有效词元（通道0峰值=a0，通道1全0静默）；片1 validLen=0（应被拒收）
export function buildAcceptanceShards(a0) {
  const shard0 = {
    tokens: [
      [0.5 * a0, 0],
      [-0.75 * a0, 0],
      [a0, 0], // 峰值词元
      [0.25 * a0, 0],
      [-a0, 0], // 负向峰值，绝对值同
      [0.6 * a0, 0],
      [0.1 * a0, 0],
      [0.9 * a0, 0],
    ],
    validLen: 8,
  };
  const shard1Empty = { tokens: [[1, 1], [2, 2]], validLen: 0 }; // 无有效词元
  return { shard0, shard1Empty };
}

// 极端样例：补齐脏值、坏分片（NaN/Inf）、重号、空池、静默通道、大动态范围
export function extremeShards(a0) {
  return {
    dirtyPadding: {
      // 3 个有效词元 + 5 个补齐脏值（含 NaN/Inf/超大值，必须被掩码忽略）
      tokens: [
        [a0, 0],
        [-a0, 0],
        [0.5 * a0, 0],
        [NaN, NaN],
        [Infinity, -Infinity],
        [1e308, 1e308],
        [-1e308, 999],
        [0, 0],
      ],
      validLen: 3,
    },
    badNaN: { tokens: [[NaN, 1], [2, 3]], validLen: 2 },
    badInf: { tokens: [[1, 2], [Infinity, 3]], validLen: 2 },
    badShape: { tokens: [[1], [2, 3]], validLen: 2 },
    badValid: { tokens: [[1, 2]], validLen: 5 },
    tiny: {
      // 小幅序列：验证不被共用步长压扁（逐输入通道独立步长）
      tokens: [
        [1e-6, 0],
        [-2e-6, 0],
        [1.5e-6, 0],
        [3e-7, 0],
      ],
      validLen: 4,
    },
    bigRange: {
      tokens: [
        [1e6, 0],
        [-1e6, 0],
        [1, 0],
        [500, 0],
      ],
      validLen: 4,
    },
  };
}
