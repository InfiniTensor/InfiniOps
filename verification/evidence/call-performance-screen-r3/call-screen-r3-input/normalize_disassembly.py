import difflib
import json
from pathlib import Path
import re

root = Path('/home/whj/infiniops-validation-20261031/call-prepared-ip-profile-r3')
normalized = {}
for side in ('legacy','candidate'):
    result = []
    for line in (root/side/'add-float-omp.disassembly.log').read_text().splitlines():
        parts = line.split('\t')
        if len(parts) < 3: continue
        instruction = parts[-1].strip()
        instruction = re.sub(r'(j[a-z]+)\s+[0-9a-f]+ .*\+0x([0-9a-f]+)>',r'\1 relative+0x\2',instruction)
        instruction = re.sub(r'call\s+[0-9a-f]+ <([^>]+)>',r'call \1',instruction)
        result.append(instruction)
    normalized[side] = result
changes = [{'legacy':old,'candidate':new} for old,new in zip(normalized['legacy'],normalized['candidate']) if old != new]
def same_after_member_shift(old,new):
    match = re.search(r'0x([0-9a-f]+)\(%r(?:ax|bx)\)',old)
    if not match: return False
    replacement = hex(int(match[1],16)+8)
    return old[:match.start()] + replacement + old[match.end(1):] == new
result = {'purpose':'normalized actual native instructions; diagnostic only', 'instruction_counts':{key:len(value) for key,value in normalized.items()}, 'all_changes_are_member_offsets_plus_eight':all(same_after_member_shift(item['legacy'],item['candidate']) for item in changes), 'differences':changes}
(root/'normalized-native-codegen.json').open('x').write(json.dumps(result,indent=2)+'\n')
(root/'normalized-native-codegen.diff').open('x').write('\n'.join(difflib.unified_diff(normalized['legacy'],normalized['candidate'],fromfile='legacy',tofile='candidate'))+'\n')
print(json.dumps({key:value for key,value in result.items() if key!='differences'},indent=2))
