"""Exercise each public input twice in separate processes with official checker."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
NODE = str(ROOT / '.local-node22/bin/node')
PACK = ROOT / '.makefun-kit/examples'
manifest = json.loads((PACK / 'reference/manifest.json').read_text())
records = []
for case in manifest['cases']:
    name = case['id']
    data = ROOT / '.local-test/input'
    data.mkdir(parents=True, exist_ok=True)
    for old in data.glob('*.in'):
        old.unlink()
    shutil.copyfile(PACK / f'input/{name}.in', data / f'{name}.in')
    answers, times = [], []
    for run in range(2):
        output = ROOT / f'output/run{run}'
        env = dict(os.environ, MAKEFUN_INPUT_DIR=str(data), MAKEFUN_OUTPUT_DIR=str(output))
        start = time.perf_counter()
        subprocess.run([NODE, 'main.ts'], cwd=ROOT, env=env, check=True, timeout=2)
        times.append(time.perf_counter() - start)
        answer = output / f'{name}.out'
        answers.append(answer.read_bytes())
        assert answer.stat().st_mode & 0o777 == 0o644
        assert output.stat().st_mode & 0o777 == 0o755
    assert answers[0] == answers[1], name + ': nondeterministic'
    checked = subprocess.run([NODE, str(PACK / 'reference/checker/pack/main.ts'),
                              str(PACK / f'input/{name}.in'),
                              str(PACK / f'reference/{name}.out'),
                              str(ROOT / f'output/run0/{name}.out')],
                             cwd=ROOT, capture_output=True, text=True, timeout=2.5)
    record = dict(case=name, passed=checked.returncode == 0, checker=checked.stdout.strip(),
                  seconds=times, identical=True, sha256=hashlib.sha256(answers[0]).hexdigest(),
                  points=case['points'] if checked.returncode == 0 else 0)
    records.append(record)
    print(f'{name}: {record["checker"]}; {max(times):.3f}s; identical', flush=True)
assert len(records) == 13
report = ROOT / 'reports'
report.mkdir(exist_ok=True)
(report / 'public-tests.json').write_text(json.dumps(records, indent=2) + '\n')
print(f'PASS {sum(r["passed"] for r in records)}/13; points {sum(r["points"] for r in records)}/100')
assert all(r['passed'] for r in records)
