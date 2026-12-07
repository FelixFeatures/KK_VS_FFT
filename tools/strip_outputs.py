"""Git clean filter: a notebook without outputs and execution counts (stdin -> stdout); the local file keeps them.

Set up once per clone:  git config filter.nbstrip.clean "python tools/strip_outputs.py"
                        git config filter.nbstrip.smudge cat
"""
import json
import sys

nb = json.loads(sys.stdin.buffer.read().decode('utf-8'))
for c in nb.get('cells', []):
    if c.get('cell_type') == 'code':
        c['outputs'] = []
        c['execution_count'] = None
sys.stdout.buffer.write((json.dumps(nb, indent=1, ensure_ascii=False) + '\n').encode('utf-8'))
