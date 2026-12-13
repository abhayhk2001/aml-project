# Design

## Context

Source is `planning/kinesquat_implementation_plan.md` §2–3. `codebase/` is the project root and working directory for all commands. No source exists yet. Later phases add `data.py`, `pose.py`, `features.py`, `train.py`, `evaluate.py`; this change must not depend on them.

## Goals / Non-Goals

**Goals:** a reproducible install, a stable CLI contract later phases plug into, and privacy-by-default repository rules.
**Non-Goals:** any ML or data logic; CI; packaging as an installable distribution.

## Decisions

- **`argparse` with subparsers, handlers imported inside the dispatch function.** Rationale: stdlib only (plan requirement) and `--help` must work before Phase 1–3 modules exist. Alternative: eager imports with stub modules — rejected, it hides missing work and forces placeholder files.
- **Handler contract:** `data.check_public(args)`, `features.run(args)`, `train.run(args)`, `evaluate.run(args)`, each taking the argparse namespace. Fixing it now lets Phases 1 and 3 land independently.
- **Errors via a small exception type caught in `main()`.** It prints message to stderr and returns nonzero. Rationale: the plan requires the failing path or rep key in the message. `ImportError` for a not-yet-built module is reported the same way.
- **`requirements.txt` holds direct pins plus the full `pip freeze`** of the reference macOS ARM64 environment, with the direct pins listed first and commented. Alternative: separate lock file — rejected, plan names one file.
- **Public data is downloaded manually** per README with `md5` verification; no download script. Rationale: the plan lists no script, files are large, and `check-public` (Phase 1) re-validates checksums anyway.
- **`.gitignore` covers `data/`, `results/`, `.venv/`, `__pycache__/`.** Directories are created on demand by commands, not committed.

## Risks / Trade-offs

- [`mediapipe==0.10.20` or pins fail to install on the machine] → install check is a phase exit criterion; report early so scope can change by Dec 5.
- [Freeze captured on one machine] → documented as the reference macOS ARM64 run.
- [Private data committed by accident] → `.gitignore` is created before any data; verify with a test file under `git status` once a repo exists.

## Open Questions

- Whether `codebase/` becomes its own git repository or is part of a larger one; affects only where `.gitignore` is verified.
