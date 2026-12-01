#!/usr/bin/env python3
"""wx_compat_bench.py — 万象（rime-schema-compare）同口径整句评测（2026-12-01）

口径对齐对象：gaboolic/rime-schema-compare
  · 语料：pinned 的《科技爱好者周刊》整期正文（纯汉字片段、≥5 字、去顿号/书名号）
  · 输入：pypinyin lazy_pinyin(Style.NORMAL) 连续小写全拼
  · 判对：同义归一（其它→其他；他/她/它→他；的/地/得→的）后整句全等
  · 字准确率：macro CER = Σ Levenshtein / Σ gold 字数
  · 引擎候选：librime in-process 一次会话、连续输入、取 menu 前 N 条

本工具只做评测：候选由 `rime_cand_probe.exe`（项目 bin）输出，schema/沙箱由
调用者准备（万象兼容沙箱见 eval/README）。LLM 行需要 `cpp/sent_score.exe`
（研究库）与 GGUF 模型，按完整 token 的 sum_ce 升序选句。

用法（研究库根目录）：
  # 引擎口径：top-1/top-3 整句 + 字准确率
  python -I eval/tools/wx_compat_bench.py engine \
      --corpus <pinned.txt> --probe ../rime-llm-ime/bin/rime_cand_probe.exe \
      --dll ../rime-llm-ime/bin/rime.dll --shared ../rime-llm-ime/bin/data \
      --user <sandbox_user_dir> --schema luna_pinyin --topn 5

  # LLM 口径：同一语料，k=2..5 句重排（候选沙箱 = 生产 sentence_over_phrase）
  python -I eval/tools/wx_compat_bench.py llm \
      --corpus <pinned.txt> --probe ... --dll ... --shared ... --user ... \
      --scorer cpp/sent_score.exe --model <model.gguf> --topk 5
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

MIN_HANZI_CHARS = 5
OPEN_Q, CLOSE_Q = "\u201c", "\u201d"
HANZI_ONLY = re.compile(r"^[\u4e00-\u9fff]+$")
ASCII_DIGIT_LETTER = re.compile(r"[0-9A-Za-z]")
DUNHAO_SHU = re.compile(r"[、]|《|》")
QUOTE_EDGE = re.compile(r'^[\s\"“”‘’]+|[\s\"“”‘’]+$')

SYN_PHRASES = [("其它", "其他")]
SYN_CHARS = [["他", "她", "它"], ["的", "地", "得"]]


def split_line(line):
    """按 ，。,. 切分（半角 . 仅非小数；弯引号深度配对）。"""
    parts, start, depth, i, n = [], 0, 0, 0, len(line)

    def emit(at):
        nonlocal start
        seg = QUOTE_EDGE.sub("", line[start:at].strip()).strip()
        if seg:
            parts.append(seg)
        start = at + 1

    while i < n:
        c = line[i]
        if depth == 0 and c in "：:" and i + 1 < n and line[i + 1] == OPEN_Q:
            emit(i)
            j = i + 2
            while j < n and line[j].isspace():
                j += 1
            start, depth, i = j, 1, j
            continue
        if c == OPEN_Q:
            if depth == 0:
                emit(i)
                depth = 1
            else:
                depth += 1
                start = i + 1
            i += 1
            continue
        if c == CLOSE_Q:
            emit(i)
            depth = max(0, depth - 1)
            i += 1
            continue
        decimal = (c == "." and i > 0 and i + 1 < n
                   and line[i - 1].isdigit() and line[i + 1].isdigit())
        if c in "，," or c == "。" or (c == "." and not decimal):
            emit(i)
        i += 1
    tail = QUOTE_EDGE.sub("", line[start:].strip()).strip()
    if tail:
        parts.append(tail)
    return parts


def eval_sentences(text):
    out = []
    for raw in text.splitlines():
        for seg in split_line(raw.strip()):
            if DUNHAO_SHU.search(seg):
                continue
            if ASCII_DIGIT_LETTER.search(seg) or not HANZI_ONLY.fullmatch(seg):
                continue
            if len(seg) >= MIN_HANZI_CHARS:
                out.append(seg)
    return out


def to_pinyin(text):
    from pypinyin import Style, lazy_pinyin
    return "".join(lazy_pinyin(text, style=Style.NORMAL, errors="ignore")).lower()


def normalize(s):
    t = s.strip()
    for a, b in sorted(SYN_PHRASES, key=lambda ab: -len(ab[0])):
        t = t.replace(a, b)
    m = {}
    for group in SYN_CHARS:
        for c in group:
            m[ord(c)] = ord(group[0])
    return t.translate(m)


def levenshtein(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[j - 1] + 1, prev[j] + 1,
                           prev[j - 1] + (0 if ca == cb else 1)))
        prev = cur
    return prev[-1]


def probe(probe_exe, dll, shared, user, schema, codes):
    p = subprocess.run(
        [str(probe_exe), str(dll), str(shared), str(user), schema],
        input="".join(c + "\n" for c in codes).encode("utf-8"),
        capture_output=True, timeout=3600)
    if p.returncode != 0:
        sys.stderr.write(p.stderr.decode("utf-8", "replace")[-2000:])
        raise SystemExit("probe failed rc=%d" % p.returncode)
    got = {}
    for ln in p.stdout.decode("utf-8", "replace").splitlines():
        if not ln.startswith("Q\t"):
            continue
        f = ln.split("\t", 6)  # Q code begin total first count texts
        if len(f) >= 7:
            got[f[1]] = f[6].split("\x1f")
    return got


def load_corpus(path):
    sents = eval_sentences(Path(path).read_text(encoding="utf-8"))
    codes = [to_pinyin(s) for s in sents]
    return [(s, c) for s, c in zip(sents, codes) if c]


def score(scorer, model, jobs):
    payload = "".join("%d\t%d\t\t%s\n" % (sid, idx, cand)
                      for sid, idx, cand in jobs)
    p = subprocess.run([str(scorer), model], input=payload.encode("utf-8"),
                       capture_output=True, timeout=7200)
    if p.returncode != 0:
        sys.stderr.write(p.stderr.decode("utf-8", "replace")[-1500:])
        raise SystemExit("scorer failed rc=%d" % p.returncode)
    out = {}
    for ln in p.stdout.decode("utf-8", "replace").splitlines():
        f = ln.split("\t")
        if len(f) >= 5:
            # (sum_ce, mean_ce)
            out[(int(f[0]), int(f[1]))] = (float(f[2]), float(f[3]))
    return out


def engine(args):
    pairs = load_corpus(args.corpus)
    got = probe(args.probe, args.dll, args.shared, args.user, args.schema,
                [c for _, c in pairs])
    rows, k_hit = [], {k: [0, 0] for k in range(1, args.topn + 1)}
    cer_sum = 0.0
    for s, c in pairs:
        cands = got.get(c, [])[:args.topn]
        pred = cands[0] if cands else ""
        cer_sum += levenshtein(normalize(pred), normalize(s)) / max(len(normalize(s)), 1)
        rec = {"gold": s, "code": c, "top": cands[:args.topn]}
        for k in k_hit:
            hit_s = s in cands[:k]
            hit_n = any(normalize(x) == normalize(s) for x in cands[:k])
            k_hit[k][0] += hit_s
            k_hit[k][1] += hit_n
            rec["top%d_strict" % k] = hit_s
            rec["top%d_norm" % k] = hit_n
        rows.append(rec)
    n = len(rows)
    out = {"n": n, "char_acc": 1.0 - cer_sum / max(n, 1)}
    for k, (hs, hn) in k_hit.items():
        out["top%d_strict" % k] = hs
        out["top%d_norm" % k] = hn
        print("top-%d  strict %d/%d (%.2f%%)  norm %d/%d (%.2f%%)" %
              (k, hs, n, 100.0 * hs / n, hn, n, 100.0 * hn / n))
    print("char_acc %.2f%%" % (100.0 * out["char_acc"]))
    out["rows"] = rows
    return out


def llm(args):
    pairs = load_corpus(args.corpus)
    got = probe(args.probe, args.dll, args.shared, args.user, args.schema,
                [c for _, c in pairs])
    rows, jobs = [], []
    for sid, (s, c) in enumerate(pairs):
        cands = got.get(c, [])[:args.topk]
        rows.append({"gold": s, "code": c, "cands": cands})
        for i, cand in enumerate(cands):
            jobs.append((sid, i, cand))
    sc = score(args.scorer, args.model, jobs)
    out = {"n": len(rows), "scored": len(jobs)}
    for k in range(1, args.topk + 1):
        ceil_n = 0
        res = {"sum": [0, 0], "mean": [0, 0]}
        for sid, r in enumerate(rows):
            cs = r["cands"][:k]
            if not cs:
                continue
            ceil_n += any(normalize(x) == normalize(r["gold"]) for x in cs)
            for mi, name in enumerate(("sum", "mean")):
                if k == 1:
                    pred = cs[0]
                else:
                    best = min(range(len(cs)),
                               key=lambda i: sc.get((sid, i), (1e18, 1e18))[mi])
                    pred = cs[best]
                res[name][0] += pred == r["gold"]
                res[name][1] += normalize(pred) == normalize(r["gold"])
        out["k%d_ceil" % k] = ceil_n
        for name, (ok_s, ok_n) in res.items():
            out["k%d_%s_strict" % (k, name)] = ok_s
            out["k%d_%s_norm" % (k, name)] = ok_n
            print("k=%d %-4s strict %d/%d (%.2f%%)  norm %d/%d (%.2f%%)"
                  "  ceiling %d/%d" %
                  (k, name, ok_s, len(rows), 100.0 * ok_s / len(rows),
                   ok_n, len(rows), 100.0 * ok_n / len(rows),
                   ceil_n, len(rows)))
    out["rows"] = rows
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("engine", "llm"):
        p = sub.add_parser(name)
        p.add_argument("--corpus", required=True)
        p.add_argument("--probe", required=True)
        p.add_argument("--dll", required=True)
        p.add_argument("--shared", required=True)
        p.add_argument("--user", required=True)
        p.add_argument("--schema", default="luna_pinyin")
        p.add_argument("--topn", type=int, default=5)
        p.add_argument("--out")
        if name == "llm":
            p.add_argument("--scorer", required=True)
            p.add_argument("--model", required=True)
            p.add_argument("--topk", type=int, default=5)
    a = ap.parse_args()
    out = engine(a) if a.cmd == "engine" else llm(a)
    if a.out:
        Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2),
                               encoding="utf-8")


if __name__ == "__main__":
    main()
