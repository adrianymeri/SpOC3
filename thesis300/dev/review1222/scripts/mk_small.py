"""PACE 2017 exact-track graphs with fewer than 500 vertices: outside the locked families by their selection rule."""
import lzma, os, json, sys
sys.path.insert(0,'/home/claude/spoc3_clone/thesis300')
import pace300 as P
R='/tmp/claude-0/s/542816192557/scratchpad/pacerepo'; O='/tmp/claude-0/s/542816192557/scratchpad/pace_small'
rows=[]
for fn in sorted(os.listdir(R+'/gr/exact')):
    if not fn.endswith('.gr.xz'): continue
    name=fn[:-6]
    text,n,m=P.convert(lzma.decompress(open(f'{R}/gr/exact/{fn}','rb').read()))
    if n>=500: continue
    tw=None
    for line in lzma.decompress(open(f'{R}/td/exact/{name}.td.xz','rb').read()).decode().splitlines():
        if line.startswith('s td'): tw=int(line.split()[3])-1; break
    try: P.check_graph(text,n)
    except ValueError as e: print(name,'skip',e); continue
    open(f'{O}/{name}.gr','wb').write(text); rows.append((name,n,m,tw))
json.dump(rows,open(O+'/index.json','w')); print(len(rows), 'graphs; n', min(r[1] for r in rows), max(r[1] for r in rows), 'tw', min(r[3] for r in rows), max(r[3] for r in rows))
