// test/ui.smoke.test.mjs — 用最小 DOM 桩驱动前端控制器，保证 UI 逻辑可运行
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));

// 极简 DOM 桩
function makeEl(id) {
  const tbody = { innerHTML: "", rows: [], appendChild() {} };
  return {
    id,
    value: "",
    innerHTML: "",
    textContent: "",
    className: "",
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
}

const els = {};
globalThis.document = {
  getElementById(id) {
    return (els[id] ||= makeEl(id));
  },
  createElement() {
    return { innerHTML: "", className: "" };
  },
};

// 预置输入（先经 getElementById 触发懒创建）
const need = ["weightInput", "alpha", "alphaVal", "useVersion", "inferValid",
  "inferTokens", "shardNo", "validLen", "shardTokens", "checkSummary",
  "mergeLog", "publishLog", "inferLog", "inferResult", "wsShape", "peaksView",
  "mergeBtn", "publishBtn", "inferBtn", "runAllChecks", "loadBadNaN"];
for (const id of need) document.getElementById(id);
els.weightInput.value = "2\n3";
els.alpha.value = "0.5";
els.useVersion.value = "1";
els.inferValid.value = "1";
els.inferTokens.value = "8,1";
els.shardNo.value = "0";
els.validLen.value = "8";
els.shardTokens.value = "1,0\n2,0";

await import("../public/js/app-ui.js");

test("前端初始化后可执行一键核验，全部通过", () => {
  els.runAllChecks.click();
  const summary = els.checkSummary.textContent;
  assert.match(summary, /通过/);
  const passCount = Number(summary.split("/")[0]);
  const total = Number(summary.split("/")[1].split(" ")[0]);
  assert.equal(passCount, total, `存在失败核验项：${summary}`);
});

test("前端验收推理输出 19.015686", () => {
  // 显式载入验收池（8 有效词元、通道1静默），再合入→发布→推理
  document.getElementById("loadAcceptance").click();
  els.mergeBtn.click();
  els.publishBtn.click();
  els.inferBtn.click();
  const log = els.inferLog.innerHTML;
  const result = els.inferResult.innerHTML;
  assert.match(log, /0\.015686/); // 日志含最大绝对误差
  assert.match(result, /19\.015686/); // 结果区含量化输出
});

test("坏分片在 UI 中被拒收", () => {
  els.loadBadNaN.click();
  els.mergeBtn.click();
  assert.match(els.mergeLog.innerHTML, /拒收/);
});
