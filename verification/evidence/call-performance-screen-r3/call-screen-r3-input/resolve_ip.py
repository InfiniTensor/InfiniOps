import bisect
import json
from pathlib import Path
import re
import subprocess

root = Path('/home/whj/infiniops-validation-20261031/call-prepared-ip-profile-r3')
results = {}
for side in ('legacy','candidate'):
    directory = root/side
    raw = json.loads((directory/'profile.raw.json').read_text())
    library = next(item['module'] for item in raw['offsets'] if item['module'].endswith('/libinfiniops.so'))
    p = subprocess.run(['nm','-n','-S','--defined-only','-C',library],capture_output=True,text=True)
    (directory/'infiniops-nm.stdout.log').write_text(p.stdout)
    (directory/'infiniops-nm.stderr.log').write_text(p.stderr)
    if p.returncode: raise RuntimeError('core symbols unavailable')
    symbols = []
    for line in p.stdout.splitlines():
        match = re.match(r'^([0-9a-f]+)\s+([0-9a-f]+)\s+([tTwWiI])\s+(.*)$',line)
        if match:
            address,size = (int(match[i],16) for i in (1,2))
            symbols.append((address,size,match[4]))
    symbols.sort()
    starts = [item[0] for item in symbols]
    grouped = {}
    unresolved = 0
    total = 0
    for item in raw['offsets']:
        if item['module'] != library: continue
        total += item['samples']
        index = bisect.bisect_right(starts,item['offset'])-1
        if index < 0 or not symbols[index][0] <= item['offset'] < symbols[index][0]+symbols[index][1]:
            unresolved += item['samples']
            continue
        symbol = symbols[index][2]
        grouped[symbol] = grouped.get(symbol,0)+item['samples']
    rows = [{'symbol':name,'samples':count,'share_of_all_samples':count/raw['samples'],'approx_ns_per_invocation_from_sampling':raw['elapsed_ns']/raw['iterations']*count/raw['samples']} for name,count in grouped.items()]
    rows.sort(key=lambda item:item['samples'],reverse=True)
    results[side] = {'purpose':'statistical diagnostic, not exact component timing','core_samples':total,'unresolved_core_samples':unresolved,'all_samples':raw['samples'],'resolved_core_symbols':rows}
(root/'resolved-core-symbols.json').open('x').write(json.dumps(results,indent=2)+'\n')
print(json.dumps({side:{**result,'resolved_core_symbols':result['resolved_core_symbols'][:15]} for side,result in results.items()},indent=2))
