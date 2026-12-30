import re
import sys

# how many commands of the queues match this pattern and are not done yet (in any of the queues), and how many of them failed
pat = re.compile(sys.argv[1])
C = set()
ok = set()
bad = set()
for f in ('todo', 'todoP', 'todoF', 'todoN', 'todoQ', 'todoD'):
    C |= {l.strip() for l in open('/data/work/%s.txt' % f)}
    for l in open('/data/work/%s.txt.log' % f, errors='replace'):
        m = re.match(r'ok \d+ s (.*)', l)
        if m:
            ok.add(m[1].strip())
        elif l.startswith('FAILED '):
            bad.add(l[7:].strip())
left = {c for c in C if pat.search(c)} - ok
print(len(left), len(left & bad))
