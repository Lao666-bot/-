# -*- coding: utf-8 -*-
"""
TextCNN vs Qwen-0.8B Benchmark 对比
=====================================
用 benchmark.py 的 127 条 TEST_CASES 测试 TextCNN 意图分类准确率。
只比较事件匹配（不比较参数，TextCNN 暂时不提取参数）。
"""

import os
import sys
import json
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

# 导入 benchmark 的 TEST_CASES
from benchmark import TEST_CASES
from textcnn_infer import TextCNNInference


def run_textcnn_benchmark():
    nlu = TextCNNInference()
    results = []
    t0 = time.time()

    print(f"\n{'#':>3} {'类别':<6} {'输入':<24} {'期望':<18} {'实际':<18} {'结果'}")
    print("-" * 100)

    for i, (inp, cat, exp_evt, exp_params, desc) in enumerate(TEST_CASES, 1):
        result = nlu.predict(inp)
        actual_evt = result.get("event")

        # 期望事件
        exp_str = exp_evt if exp_evt else "null"
        act_str = actual_evt if actual_evt else "null"
        passed = (actual_evt == exp_evt)

        status = "PASS" if passed else "FAIL"
        print(f"{i:>3} {cat:<6} {inp:<24} {exp_str:<18} {act_str:<18} {status}")

        results.append({
            "input": inp, "category": cat, "description": desc,
            "expect": exp_evt, "actual": actual_evt, "passed": passed,
        })

    elapsed = time.time() - t0

    # 统计
    overall_pass = sum(1 for r in results if r["passed"])
    total = len(results)

    print(f"\n{'='*60}")
    print(f"  TextCNN Benchmark 结果")
    print(f"{'='*60}")
    print(f"\n  总计: {overall_pass}/{total}  ({overall_pass/total*100:.1f}%)")
    print(f"  耗时: {elapsed:.1f}s  (平均 {elapsed/total*1000:.1f}ms/条)")

    # 按类别
    categories = {}
    for r in results:
        categories.setdefault(r["category"], {"total": 0, "pass": 0, "fails": []})
        categories[r["category"]]["total"] += 1
        if r["passed"]:
            categories[r["category"]]["pass"] += 1
        else:
            categories[r["category"]]["fails"].append(r)

    cat_labels = {"normal": "正常指令", "fuzzy": "模糊/省略", "oob": "无关/超范围", "scene": "场景", "multi": "多设备"}
    for cat in ["normal", "fuzzy", "oob", "scene", "multi"]:
        if cat not in categories:
            continue
        c = categories[cat]
        rate = c["pass"] / c["total"] * 100
        print(f"\n  {cat_labels.get(cat, cat)} ({cat}): {c['pass']}/{c['total']} ({rate:.0f}%)")

    # 失败详情
    fails = [r for r in results if not r["passed"]]
    if fails:
        print(f"\n{'='*60}")
        print(f"  失败用例 ({len(fails)} 条)")
        print(f"{'='*60}")
        for r in fails:
            print(f"\n  [{r['category']}] {r['input']}  ({r['description']})")
            print(f"    期望: {r['expect']}, 实际: {r['actual']}")

    # 与 0.8B 对比
    print(f"\n{'='*60}")
    print(f"  对比")
    print(f"{'='*60}")
    print(f"  Qwen-0.8B (no-gate):  92/93  (98.9%)  [旧 benchmark 93 条]")
    print(f"  TextCNN:              {overall_pass}/{total}  ({overall_pass/total*100:.1f}%)  [benchmark {total} 条]")

    # 保存
    out_path = os.path.join(BASE_DIR, "textcnn_benchmark.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total": total,
            "passed": overall_pass,
            "accuracy": round(overall_pass / total * 100, 1),
            "elapsed_seconds": round(elapsed, 1),
            "details": results,
        }, f, ensure_ascii=False, indent=2)
    print(f"\n[结果已保存] {out_path}")


if __name__ == "__main__":
    run_textcnn_benchmark()
