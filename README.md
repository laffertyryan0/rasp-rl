# RASP-R1

Reinforcement-learned RASP program synthesis for memory-efficient transformer algorithms and language modeling. Built on the reusable autonomous development template.

- `AGENTS.md`: generic agent operating manual (inherited unchanged).
- `project/MISSION.md`: research objective and scientific design.
- `project/ROADMAP.md`: milestone sequence.
- `project/STATE.md`: handoff and current task.
- `project/DECISIONS.md`: research choices and approval boundaries.
- `docs/RESEARCH.md`: technical research notes.
- `docs/DSL.md`: typed causal RASP DSL specification and interpreter semantics.
- `docs/TRACR_FEASIBILITY.md`: milestone 3 Tracr capability/conformance report (Tracr not installed; no compiled results).
- `docs/AUTOMATION.md`: inherited setup and security runbook.

Run `bash project/check.sh` for project tests and `python3 -m unittest discover -s automation/tests -v` for generic automation checks. The initial implementation is only a package skeleton. The first agent task is the typed causal RASP DSL. No live Tinker execution or paid experiments are authorized.

Configure your fork independently following `docs/AUTOMATION.md`. Keep generic automation unchanged unless making reviewed control-plane improvements. Use the same PR workflow for development and record owner feedback in project state.
