"""Verify model reproducibility and run the final isolated worktree gate."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
report = ROOT / 'reports'
report.mkdir(exist_ok=True)
before = hashlib.sha256((ROOT / 'model.json').read_bytes()).hexdigest()
start = time.perf_counter()
subprocess.run(['python3', 'tools/train.py'], cwd=ROOT, check=True)
elapsed = time.perf_counter() - start
after = hashlib.sha256((ROOT / 'model.json').read_bytes()).hexdigest()
assert before == after, 'model changed across training runs'
assert elapsed < 2, f'Training process exceeded 2s: {elapsed}'
node = ROOT / '.local-node22/bin/node'
env = dict(os.environ, HOME=str(ROOT / '.local-home'),
           XDG_CONFIG_HOME=str(ROOT / '.local-home/config'),
           TMPDIR=str(ROOT / '.local-tmp'), MAKEFUN_OFFLINE='1',
           PATH=str(node.parent) + os.pathsep + os.environ.get('PATH', ''))
result = subprocess.run([str(node), '.makefun-kit/cli/makefun.mjs', 'check',
                         '--worktree', '--json'], cwd=ROOT, env=env,
                        capture_output=True, text=True, timeout=90)
(report / 'check.json').write_text(result.stdout)
checks = json.loads(result.stdout)
counts = {}
for check in checks['checks']:
    counts[check['status']] = counts.get(check['status'], 0) + 1
assert result.returncode == 0 and checks['ok'] and not checks['failed']
files = subprocess.run(['git', 'ls-files', '--cached', '--others', '--exclude-standard'],
                       cwd=ROOT, check=True, capture_output=True, text=True).stdout.splitlines()
evidence = dict(training_process_seconds=elapsed, model_sha256=after,
                model_byte_identical=True, check_counts=counts, failed=checks['failed'],
                files=[dict(path=f, bytes=(ROOT / f).stat().st_size) for f in sorted(files)])
(report / 'final.json').write_text(json.dumps(evidence, indent=2) + '\n')
print(json.dumps(evidence, indent=2))
print(subprocess.run(['git', 'status', '--short'], cwd=ROOT, check=True,
                     capture_output=True, text=True).stdout)
