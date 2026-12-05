Undervisited Radar

Runtime: Node.js 22.18+, no runtime dependencies. Execute node main.ts.
Inputs default to /input/*.in; outputs default to /output/*.out.
Override with MAKEFUN_INPUT_DIR and MAKEFUN_OUTPUT_DIR.
Output directories are 0755, files 0644.

The model uses 20 temporal/engagement features and 80 depth-3 logistic
GBDT trees (learning rate 0.08, L2 lambda 3, deterministic histogram bins).
Drift is the median log seven-day volume ratio across established games
(visits >= 25000). Drift below -0.115 yields no picks; otherwise top-K is
10 above 0.1, 3 below -0.015, and 6 in between. IDs only break score ties;
names, creators, dates and IDs are not prediction features.

Training only (not invoked by main.ts):
  uv pip install --target .local-deps numpy==2.3.5 xgboost-cpu==3.4.1
  python3 tools/train.py

The small tools/gbdt.py binding calls the official XGBoost CPU C API from
.local-deps. Neither its library nor NumPy is needed to run the entry.
Training uses only the 12 public practice snapshots. Each validation fold
withholds a whole week; the final model fits all 12. Public scores on this
final fit are in-sample, not independent estimates of hidden performance.
Final LOWO passes 9/12 at bar 0.4; the public final-fit checker passes 13/13.

Verification (put Node 22 on PATH):
  python3 tools/verify.py
  node .makefun-kit/cli/makefun.mjs check --worktree

verify.py isolates each case, executes twice under the 2-second cap, checks
byte equality and permissions, and invokes the official kit checker.
Ignored reports/ contains training and test evidence; ignored output/ holds
answers. The model is text JSON with fitted tree weights, not executable code.
Local check does not verify live recordings or submission-only gates.
