import re, sys, collections

src = sys.argv[1]
dst = sys.argv[2]
cap = int(sys.argv[3]) if len(sys.argv) > 3 else 150

def unesc(s):
    out = []
    i = 0
    while i < len(s):
        c = s[i]
        if c == '\\' and i + 1 < len(s):
            n = s[i + 1]
            if n == 't':
                out.append('\t'); i += 2; continue
            if n == 'n':
                out.append('\n'); i += 2; continue
            if n == 'r':
                out.append('\r'); i += 2; continue
            if n == '\\':
                out.append('\\'); i += 2; continue
            out.append(n); i += 2; continue
        out.append(c); i += 1
    return ''.join(out)

wcount = 0
by_len = collections.Counter()
rows = []
seen_code = set()
with open(src, 'r', encoding='utf-8', errors='replace') as f:
    for line in f:
        if not line.startswith('W\t'):
            continue
        fld = line.rstrip('\n').split('\t')
        wcount += 1
        if len(fld) < 12:
            continue
        code = unesc(fld[4])
        ctx = unesc(fld[5])
        status = fld[10] if len(fld) > 10 else ''
        if status != 'ok':
            continue
        if not re.fullmatch(r'[a-z]{4,40}', code):
            continue
        if not ctx:
            continue
        by_len[len(code)] += 1
        if code in seen_code:
            continue
        seen_code.add(code)
        rows.append((code, ctx))

print('W rows=%d  ok+pure+ctx uniq codes=%d' % (wcount, len(rows)))
print('code len hist:', dict(sorted(by_len.items())))
if len(rows) > cap:
    step = max(1, len(rows) // cap)
    rows = rows[::step][:cap]
with open(dst, 'w', encoding='utf-8', newline='\n') as f:
    for code, ctx in rows:
        f.write(code + '\t' + ctx.replace('\t', ' ') + '\n')
print('wrote %d rows -> %s' % (len(rows), dst))
