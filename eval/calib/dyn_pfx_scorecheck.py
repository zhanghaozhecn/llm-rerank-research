#!/usr/bin/env python3
"""检查导出的动态前缀门：用 dump 的 59 维特征复算 q（Python 独立实现）。

读 `eval/lgb/prefix_dyn_gate_model.lua`（f 1-based；l/r 树内 1-based）与
`dynpfx` 行；打印 Python 复算分与 C++ dump 分的差异。用于定位树推理/特征
范围问题（q 全 0 时先跑这个）。
"""
import re
import sys

sys.stdout.reconfigure(encoding="utf-8")


def load_model(path):
    s = open(path, encoding="utf-8").read()
    trees = []
    for m in re.finditer(
            r"\{f=\{([^}]*)\},t=\{([^}]*)\},l=\{([^}]*)\},r=\{([^}]*)\},"
            r"v=\{([^}]*)\}\}", s):
        f = [int(x) for x in m.group(1).split(",") if x]
        t = [float(x) for x in m.group(2).split(",") if x]
        l = [int(x) for x in m.group(3).split(",") if x]
        r = [int(x) for x in m.group(4).split(",") if x]
        v = [float(x) for x in m.group(5).split(",") if x]
        trees.append((f, t, l, r, v))
    tau = float(re.search(r"tau=([0-9.eE+-]+)", s).group(1))
    feats = re.search(r"feats=\{([^}]*)\}", s).group(1)
    feats = [x.strip().strip('"') for x in feats.split(",") if x.strip()]
    return trees, tau, feats


def predict(trees, x):
    s = 0.0
    for f, t, l, r, v in trees:
        node = 1                      # 1-based, 叶节点处 f=0
        while f[node - 1] != 0:
            fi = f[node - 1] - 1
            node = l[node - 1] if x[fi] <= t[node - 1] else r[node - 1]
        s += v[node - 1]
    if s > 35:
        return 1.0
    if s < -35:
        return 0.0
    return 1.0 / (1.0 + pow(2.718281828459045, -s))


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "eval/lgb/prefix_dyn_gate_model.lua"
    dump = sys.argv[2] if len(sys.argv) > 2 else ""
    trees, tau, feats = load_model(model)
    print(f"[model] trees={len(trees)} tau={tau} feats={len(feats)}")
    n = 0
    bad = 0
    for line in open(dump, encoding="utf-8"):
        if not line.startswith("dynpfx: "):
            continue
        f = line[len("dynpfx: "):].rstrip("\n").split("\t")
        x = [float(v) for v in f[4:4 + len(feats)]]
        q_cpp = float(f[3])
        q_py = predict(trees, x)
        n += 1
        if abs(q_py - q_cpp) > 1e-6:
            bad += 1
            if bad <= 5:
                print(f"[diff] {f[0]} {f[2]} cpp={q_cpp:.6f} py={q_py:.6f}")
    print(f"[check] rows={n} diff={bad}")


if __name__ == "__main__":
    main()
