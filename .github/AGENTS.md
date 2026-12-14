# AGENTS.md — .github/

CI/CD workflows, automation, and templates.

- Keep required checks and matrix in workflow files only.
- Keep instruction docs long-lived (no mutable values).
- Treat workflow/job renames as breaking for tooling; change only intentionally.
- When CI behavior changes, align contributor-facing docs.
- For build-system behavior changes, suggest updating/validating CI workflows in `.github/workflows/`.

## ABI checks
- The C API and C++ runtime workflows compare their package against the build of the PR's exact base commit, via `.github/actions/abi-check`. Settings live in `.abicheck.yml` and `.github/abi-suppressions.yml`.
- A PR labelled `API/ABI breaking change` before the run starts may break compatibility; analysis and build errors still fail.
- A missing base package means the base commit's build never ran or its artifact expired; rebase onto a newer base.
