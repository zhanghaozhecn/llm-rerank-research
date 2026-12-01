#!/usr/bin/env python3
"""dynpfx dump → lua_host 用例（插件侧动态前缀对拍用）。

读源码版 filter 的 `RIME_LLM_PREFIX_DYN_DUMP` 输出，生成
`rime-llm-rerank/cpp/dyn_cases.lua`（CASES = 每窗 pool/win/gen/CE），
供 `lua_host.exe smoke_prefix_dyn.lua` 用插件 lua 复算。

跑法：python eval/calib/gen_dyn_lua_cases.py <dump> [--out <lua>]
"""
import argparse
import json
import sys

sys.stdout.reconfigure(encoding="utf-8")


def parse(path):
    cases = []
    cur = None
    for line in open(path, encoding="utf-8"):
        if line.startswith("dynraw: "):
            cur = line[len("dynraw: "):].rstrip("\n")
            cases.append(cur)
    return cases


def lua_str(s):
    return json.dumps(s, ensure_ascii=False)


def esc_chars(s):
    # 只保留候选文本里合法的中文/字母（转义与 lua 字符串一致）
    return json.dumps(s, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--out", default="../rime-llm-rerank/cpp/dyn_cases.lua")
    a = ap.parse_args()
    raws = parse(a.dump)
    out = ["-- 自动生成：eval/calib/gen_dyn_lua_cases.py（勿手改）", "return {"]
    n = 0
    for raw in raws:
        p = raw.split("|")
        if len(p) < 8:
            continue
        code, seg0, seg1, eff, npool = p[0], int(p[1]), int(p[2]), int(p[3]), int(p[4])
        win = [int(x) for x in p[5][len("win="):].split(",") if x]
        pool = []
        body = p[6][len("pool="):]
        for ent in body.split(";"):
            if not ent:
                continue
            i, text, st, en, tail = ent.split(":")
            typ, c1, c2, c3 = tail.split(",")
            pool.append((int(i), text, int(st), int(en), typ,
                         float(c1), float(c2), float(c3)))
        gen = []
        gbody = p[7][len("gen="):] if len(p) > 7 else ""
        for ent in gbody.split(";"):
            if not ent:
                continue
            text, score, lead, le = ent.split("~")
            gen.append((text, float(score), lead, int(le)))
        if not gen or not pool or len(win) < 2:
            continue
        # 保留全池（n_pool / n_single 口径与源码版一致）；无 CE 靠 ce3map 缺省跳过
        if len(pool) < 2:
            continue
        win = [i + 1 for i in win if i < len(pool)]
        out.append(" {")
        out.append(f"  code={lua_str(code)}, seg_start={seg0}, "
                   f"seg_end={seg1}, ctx={eff},")
        alls = []
        for i, text, st, en, typ, c1, c2, c3 in pool:
            alls.append("{i=%d,t=%s,s=%d,e=%d,typ=%s,ce={%.9g,%.9g,%.9g}}"
                        % (i, lua_str(text), st, en, lua_str(typ), c1, c2, c3))
        out.append("  all={" + ",".join(alls) + "},")
        out.append("  win={" + ",".join(str(i) for i in win) + "},")
        gs = []
        for text, score, lead, le in gen:
            gs.append("{text=%s,s=%.9g,lead=%s,le=%d}"
                      % (lua_str(text), score, lua_str(lead), le))
        out.append("  gen={" + ",".join(gs) + "},")
        out.append(" },")
        n += 1
    out.append("}")
    open(a.out, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print(f"[gen] cases={n} → {a.out}")


if __name__ == "__main__":
    main()
