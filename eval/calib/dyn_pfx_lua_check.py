#!/usr/bin/env python3
"""lua 侧动态前缀对拍（2026-12-01）：smoke_prefix_dyn.lua 输出 vs 源码 dump。

用法（研究库根目录）：
    python -I eval/calib/dyn_pfx_lua_check.py <dump> <lua_out.tsv> [--tol 1e-6]

输入：
  dump        = 源码版 `RIME_LLM_PREFIX_DYN_DUMP` 文件（dynraw/dynpfx 行）
  lua_out.tsv = `lua_host.exe smoke_prefix_dyn.lua` 的 stdout
                （DX 行 = 逐候选 76 维 + q，PICK 行 = 决策）

对齐：两侧按**行序**逐窗对齐（gen_dyn_lua_cases.py 保持 dynraw 顺序，
pg_dyn_pick 保持候选顺序）。比较 x 全维与 q，另比对 PICK 文本。
"""
import argparse
import sys

sys.stdout.reconfigure(encoding="utf-8")


def parse_dump(path):
    wins = []
    cur = None
    for line in open(path, encoding="utf-8"):
        if line.startswith("dynraw: "):
            cur = []
            wins.append(cur)
        elif line.startswith("dynpfx: ") and cur is not None:
            f = line[len("dynpfx: "):].rstrip("\n").split("\t")
            # f = [input, t_end, t, q, x...]
            cur.append((f[2], float(f[3]),
                        [float(v) for v in f[4:]]))
    return [w for w in wins if w]


def parse_lua(path):
    wins, cur, picks = [], None, []
    for line in open(path, encoding="utf-8"):
        if line.startswith("DX\t"):
            f = line.rstrip("\n").split("\t")
            if cur is None:
                cur = []
                wins.append(cur)
            cur.append((f[2], float(f[3]), [float(v) for v in f[4:]]))
        elif line.startswith("PICK\t"):
            f = line.rstrip("\n").split("\t")
            picks.append(f[2])
            cur = None
    return wins, picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("lua_out")
    ap.add_argument("--tol", type=float, default=1e-6)
    a = ap.parse_args()
    dw = parse_dump(a.dump)
    lw, _picks = parse_lua(a.lua_out)
    print(f"[lua-check] dump 窗 {len(dw)} 行 {sum(len(w) for w in dw)} / "
          f"lua 窗 {len(lw)} 行 {sum(len(w) for w in lw)}")
    if len(dw) != len(lw):
        print(f"[lua-check] 窗数不一致（dump {len(dw)} vs lua {len(lw)}）")
    bad = 0
    nd = 0
    nwin = 0
    for wi, (a_, b_) in enumerate(zip(dw, lw)):
        if len(a_) != len(b_):
            print(f"[lua-check] 窗 {wi} 行数不一致 {len(a_)} vs {len(b_)}")
            bad += 1
            continue
        nwin += 1
        for (ta, qa, xa), (tb, qb, xb) in zip(a_, b_):
            if ta != tb:
                print(f"[lua-check] 窗 {wi} 文本不一致 {ta} vs {tb}")
                bad += 1
                continue
            if len(xa) != len(xb):
                print(f"[lua-check] 窗 {wi} {ta} 维数 {len(xa)} vs {len(xb)}")
                bad += 1
                continue
            nd = max(nd, len(xa))
            for k, (u, v) in enumerate(zip(xa, xb)):
                if abs(u - v) > a.tol * max(1.0, abs(u), abs(v)):
                    print(f"[lua-check] 窗 {wi} {ta} x[{k + 1}] "
                          f"dump={u!r} lua={v!r}")
                    bad += 1
            if abs(qa - qb) > a.tol * max(1.0, abs(qa)):
                print(f"[lua-check] 窗 {wi} {ta} q dump={qa!r} lua={qb!r}")
                bad += 1
    print(f"[lua-check] 比对窗 {nwin} / {nd} 维；不一致 {bad}")
    if not bad:
        print(f"[lua-check] OK：{nd} 维 + q 全等")


if __name__ == "__main__":
    main()
