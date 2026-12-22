# Agent Docs

Working documents and cross-machine handoff notes covering the 2026-08-27 initial analysis pass
(`efb8c0a`), the 2026-12-20 lock-free 256-thread Hilbert SMS + `arrangeHybridFrame()` overhaul +
reference `e8e65e62` parity pass (`c6c0afb` / `f81c4a1`), the 2026-12-21 adaptive search grid and
multi-backend GPU comparison suite (`e3a8617`), and the 2026-12-22 self-contained `reference/`
consolidation.

- **[HANDOFF.md](HANDOFF.md)** — **Start here on a new machine:** 5-minute environment & preset
  bootstrap, `reference/` integrity check, non-negotiable physics/kernel invariants, `vs2022-compare-*`
  comparison commands, VRAM notes, and key file map.
- [code_analysis.md](code_analysis.md) — current architecture walkthrough, per-module notes,
  adaptive search grid details, system audit fixes, and historical correctness fixes.
- [optimization_report.md](optimization_report.md) — chronological optimization log from the
  RTX 4090 baseline (`32.7 -> 28.6 ms`) through the RTX 5090 native `sm_120` 256-thread Hilbert
  SMS, longest-axis median split, strided row cursor, and grid overhaul (`25.51 -> 15.69 ms` at
  200f), including rejected experiments and reproduction commands.
- [known_issues.md](known_issues.md) — resolved system audit findings, remaining dead-code
  landmines, deferred performance ideas, and cleanup debt.
