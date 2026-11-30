# lead_absent 归因：这些 lead 在「万象词库（本机生产引擎词典）」/「luna 词库（研究
# 探针 luna_mixed 用的词典）」里是否存在，且读音码是否匹配输入切片。
import json
import re
from pathlib import Path

HERE = Path(__file__).parent
COHORT = HERE / "cohort64_big_mnn.jsonl"
WX = Path.home() / "AppData/Roaming/Rime/wanxiang.dict.yaml"
LUNA = Path("C:/Program Files/Rime/weasel-0.17.4/data/luna_pinyin.dict.yaml")


def norm(s):
    return re.sub(r"[\s'|]", "", s.lower())


# 1) 收集 lead_absent 的 (lead, code[:le])
leads = {}
for line in open(COHORT, encoding="utf-8"):
    r = json.loads(line)
    code = r["code"]
    if len(code) < 4:
        continue
    gs = [dict(text=g[0], score=g[1], lead=g[2], lead_end=g[3])
          for g in (r.get("gen") or []) if g[2] and g[3] is not None]
    if not gs:
        continue
    gs.sort(key=lambda x: -x["score"])
    by = {}
    mx = gs[0]["score"]
    for g in gs:
        w = 2.718281828459045 ** (g["score"] - mx)
        e = by.setdefault(g["lead"], [0.0, g["lead_end"], g["text"]])
        e[0] += w
    lead, (_, le, _) = max(by.items(), key=lambda kv: (kv[1][0], kv[0]))
    le = int(le)
    if not (le < len(code) and len(by[lead][2]) - len(lead) >= 2):
        continue
    eng = [e for e in (r.get("eng") or []) if e[5] is not None]
    pool = [(e[0], e[1], e[2]) for e in eng]
    if len(pool) < 2:
        continue
    if any(c[0] == lead and c[1] == 0 and c[2] == le for c in pool):
        continue
    leads.setdefault(lead, set()).add(code[:le])
print("unique lead_absent leads:", len(leads))


def scan(path, name):
    if not path.exists():
        print(f"{name}: missing {path}")
        return {}
    got = {}
    with open(path, encoding="utf-8", errors="ignore") as f:
        started = False
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            if line.rstrip() == "...":
                started = True
                continue
            if not started:
                continue
            fl = line.rstrip("\n").split("\t")
            if len(fl) < 2:
                continue
            w = fl[0]
            if w in leads:
                got.setdefault(w, set()).add(norm(fl[1]))
    print(f"{name}: entries={len(got)}")
    return got


wx = scan(WX, "wanxiang")
luna = scan(LUNA, "luna")

stat = {"wx_ok": 0, "wx_bad_reading": 0, "wx_absent": 0,
        "luna_ok": 0, "luna_absent": 0, "wx_ok_luna_absent": 0}
ex_ok, ex_bad, ex_abs = [], [], []
for lead, codes in leads.items():
    wcodes = wx.get(lead, set())
    lcodes = luna.get(lead, set())
    ok = any(any(c == code or c.startswith(code) for c in wcodes)
             for code in codes)
    lok = any(any(c == code or c.startswith(code) for c in lcodes)
              for code in codes)
    if ok:
        stat["wx_ok"] += 1
        if not lok:
            stat["wx_ok_luna_absent"] += 1
        if len(ex_ok) < 8:
            ex_ok.append((lead, sorted(codes)[:2], sorted(wcodes)[:3]))
    elif wcodes:
        stat["wx_bad_reading"] += 1
        if len(ex_bad) < 8:
            ex_bad.append((lead, sorted(codes)[:2], sorted(wcodes)[:3]))
    else:
        stat["wx_absent"] += 1
        if len(ex_abs) < 8:
            ex_abs.append((lead, sorted(codes)[:2]))
    if lok:
        stat["luna_ok"] += 1
    else:
        stat["luna_absent"] += 1

n = len(leads)
print({k: f"{v} ({100*v/n:.1f}%)" for k, v in stat.items()})
print("\n万象有且读音匹配:", ex_ok)
print("\n万象有但读音不匹配:", ex_bad)
print("\n万象也没有:", ex_abs)
