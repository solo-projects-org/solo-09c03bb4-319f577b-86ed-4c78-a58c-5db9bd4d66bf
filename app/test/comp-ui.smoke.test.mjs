// test/comp-ui.smoke.test.mjs — 低秩补偿区前端控制器的最小 DOM 桩冒烟
import test from "node:test";
import assert from "node:assert/strict";

function makeEl(id) {
  const tbody = { innerHTML: "", rows: [], appendChild() {} };
  const el = {
    id,
    value: "",
    innerHTML: "",
    textContent: "",
    className: "",
    style: {},
    listeners: {},
    _tbody: tbody,
    appendChild() {},
    addEventListener(ev, fn) {
      this.listeners[ev] = fn;
    },
    click() {
      this.listeners.click && this.listeners.click();
    },
    querySelector(sel) {
      if (sel === "tbody") return tbody;
      return { innerHTML: "", appendChild() {} };
    },
  };
  return el;
}

const els = {};
globalThis.document = {
  getElementById(id) {
    return (els[id] ||= makeEl(id));
  },
  createElement() {
    return { innerHTML: "", className: "", style: {}, appendChild() {} };
  },
};

// 预置补偿区表单默认值
const preset = {
  compVersionMode: "golden",
  compQw: "1\n3",
  compQScale: "0.5",
  compWfp: "1\n3",
  compR: "1",
  compEta: "0.005",
  compA: "1\n1",
  compB: "0.1",
  compBatchNo: "10",
  compValidLen: "1",
  compTokens: "10,1",
  compSteps: "3",
  compRollbackS: "0",
  compEvalToken: "10,1",
};
for (const [id, val] of Object.entries(preset)) {
  const el = document.getElementById(id);
  el.value = val;
}

await import("../public/js/app-ui.js");

test("补偿区：一键 GSB 轨迹渲染拒收/撤回/回退与金标准数值", () => {
  els.compRunGolden.click();
  const log = els.compGoldenLog.innerHTML;
  assert.match(log, /\[10,1\]/);
  assert.match(log, /重号/);
  assert.match(log, /越界/);
  assert.match(log, /撤末批|撤回批号 8/);
  assert.match(log, /退至 0 步/);
  // 任务书金标准常量必须出现在对照日志中
  assert.match(log, /0\.000337/);
  assert.match(log, /13\.024379/);
  // 会话徽标与评估区已渲染
  assert.match(els.compSessionBadge.textContent, /GSB/);
  assert.match(els.compEvalResult.innerHTML, /补偿后/);
  assert.match(els.compPaddedView.innerHTML, /补偿前/);
});

test("补偿区：手动建会话→收批→跑3步→测试词元 全链路无异常", () => {
  els.compCreateSession.click();
  assert.match(els.compSessionBadge.textContent, /会话已建/);
  els.compCollect.click();
  assert.match(els.compBatchLog.innerHTML, /收批成功/);
  els.compTrain.click();
  assert.match(els.compTrainLog.innerHTML, /同步梯度下降/);
  els.compEval.click();
  assert.match(els.compEvalResult.innerHTML, /yComp|补偿后/);
  // 回退到 0 步
  els.compRollbackS.value = "0";
  els.compRollback.click();
  assert.match(els.compTrainLog.innerHTML, /退至步 s=0/);
  // 撤末批
  els.compWithdrawLast.click();
  assert.match(els.compBatchLog.innerHTML, /已撤末批/);
});

test("补偿区：非法参数建会话被拒收并写入日志，不抛出", () => {
  els.compR.value = "0";
  els.compCreateSession.click();
  assert.match(els.compSessionBadge.textContent, /拒收/);
  assert.match(els.compSessionLog.innerHTML, /r 必须是正整数/);
  // 恢复合法值，后续操作仍可用
  els.compR.value = "1";
  els.compCreateSession.click();
  assert.match(els.compSessionBadge.textContent, /会话已建/);
});

test("补偿区：非法收批（重号/越界）被拒且日志可见", () => {
  els.compBatchNo.value = "10";
  els.compTokens.value = "10,1";
  els.compCollect.click(); // 首次收批成功
  els.compCollect.click(); // 同号再收 → 重号
  assert.match(els.compBatchLog.innerHTML, /重号/);
  els.compBatchNo.value = "1e9";
  els.compCollect.click();
  assert.match(els.compBatchLog.innerHTML, /越界/);
});
