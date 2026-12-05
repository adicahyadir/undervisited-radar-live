"""Final checks only: never train or modify model weights."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
start = time.perf_counter()
weights = (ROOT / 'model.json').read_bytes()
model = json.loads(weights)
assert len(model['trees']) == 80 and len(model['features']) == 20
assert model['max_depth'] == 3 and model['reg_lambda'] == 3
assert model['learning_rate'] == 0.08
print('MODEL VALID', hashlib.sha256(weights).hexdigest(), flush=True)
for name in ['.local-deps', '.local-node', '.local-cache', '.local-tmp', '.local-home']:
    path = ROOT / name
    if path.exists():
        shutil.rmtree(path)
    print('REMOVED', name, flush=True)
node = ROOT / '.local-node22/bin/node'
assert node.is_file()
subprocess.run(['python3', 'tools/verify.py'], check=True, timeout=17)
# Keep CLI context project-local without restoring the removed temp directories.
home = ROOT / 'output/check-home'
home.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, MAKEFUN_OFFLINE='1', HOME=str(home),
           XDG_CONFIG_HOME=str(home / 'config'), TMPDIR=str(home))
result = subprocess.run([str(node), '.makefun-kit/cli/makefun.mjs', 'check',
                         '--worktree', '--json'], env=env, capture_output=True,
                        text=True, timeout=9)
(ROOT / 'reports/check.json').write_text(result.stdout)
report = json.loads(result.stdout)
counts = {}
for check in report['checks']:
    counts[check['status']] = counts.get(check['status'], 0) + 1
assert result.returncode == 0 and report['ok'] and not report['failed']
assert (ROOT / 'model.json').read_bytes() == weights
files = subprocess.run(['git', 'ls-files', '--cached', '--others', '--exclude-standard'],
                       capture_output=True, text=True, check=True).stdout.splitlines()
summary = dict(check_counts=counts, failed=report['failed'], files=sorted(files),
               elapsed_seconds=time.perf_counter() - start, model_unchanged=True)
(ROOT / 'reports/finish.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps(summary, indent=2), flush=True)
