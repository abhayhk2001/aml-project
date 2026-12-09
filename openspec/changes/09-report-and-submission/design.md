# Design

## Context

Phase 5 is the last change and runs in parallel with Phase 4 for everything that does not depend on the final numbers. The course deadline is fixed, so this change lists what must be done in what order and what is checked before submission.

## Decisions

- **Draft early, quote late.** Method, data and limitation sections can be written now. Results sections are filled only from the verified hand-off.
- **Negative results are first-class.** Plan §1 states that a well-executed negative or inconclusive result fulfills the experiment. The report uses the decision text as produced and does not frame it as failure.
- **Public repo is a strict allow-list.** Only source, tests, README, requirements and the capture protocol are staged. `data/`, `results/`, `.venv/` and caches stay out, per the `.gitignore`.
- **Video is human-made.** Slides and narration are the team's own. No AI-generated slides or video, per course rules.
- **Grader view.** A teammate who did not build the artifacts opens every link in a clean session before submission.

## Risks

- Deadline Dec 13, 11:59 p.m. Central. A missing Gradescope member or an unlisted page is a failed submission; the receipt is checked.
- Confidential-data description must not reveal participant identities or raw data.
