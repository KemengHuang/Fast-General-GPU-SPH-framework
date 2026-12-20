# Agent Docs

Working documents covering the 2026-08-27 initial analysis & optimization pass (commit `efb8c0a`)
through the 2026-12-20 lock-free 256-thread Hilbert SMS, `arrangeHybridFrame()` overhaul, system
audit, and commit `e8e65e62` numerical-parity pass (commit `c6c0afb`). The follow-up
covers GPU scene initialization, grid scratch reuse, bounded shared traversal and the
[small CUDA regression suite](../tests/hybrid_regression.py).

- [code_analysis.md](code_analysis.md) — current architecture walkthrough, per-module notes,
  system audit fixes, and historical correctness fixes.
- [optimization_report.md](optimization_report.md) — chronological optimization log from the
  RTX 4090 baseline (`32.7 → 28.6 ms`) through the RTX 5090 native `sm_120` 256-thread Hilbert
  SMS + grid arrange overhaul (`25.51 → 16.65 ms` at 200f, `1.47x–1.71x` speedup over reference
  commit `e8e65e62` with verified multi-frame numerical parity), including rejected experiments
  and reproduction commands.
- [known_issues.md](known_issues.md) — resolved system audit findings, remaining dead-code
  landmines, deferred performance ideas, and cleanup debt.
