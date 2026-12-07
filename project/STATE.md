# State — template upstream

Bootstrap: generic framework extracted from the RASP-R1 starter. NanoBot 0.4.2 is the shell-capable harness; a separate verifier and publisher are implemented. Local tests cover path validation, ordinary writes/deletions, inert control-plane proposals, symlinks, size limits and export roundtrips. Live NanoBot, provider billing, and GitHub workflow execution are not yet verified. No live credentials or spending authorized.

Next: owner smoke-test a manually dispatched run; then improve reliability based on actual evidence. If working before deployment, add a mock/integration smoke test for the pinned NanoBot CLI and sandbox. See roadmap.
