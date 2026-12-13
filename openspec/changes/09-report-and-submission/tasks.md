# Tasks

## 0. Preflight (stop if any check fails)

- [ ] 0.1 Course spec and approved-disclosure list read. Verify: `test -f planning/kinesquat_implementation_plan.md` and `test -f ../proposal/cs441_final_project_spec.txt` (paths relative to the codebase folder; adjust if the workspace is moved).
- [ ] 0.2 Method and data sections can start now. Verify: this check passes without `results/final/` present.
- [ ] 0.3 Results sections need the verified hand-off. Verify before quoting any number: `test -d results/final` and `openspec/changes/08-run-frozen-evaluation/tasks.md` shows 2.1 and 2.2 checked.

## 1. Report (Dec 10–11)

- [ ] 1.1 Write the method, data, public training, self-recorded test and limitation sections. Verify: each section names its source artifact (manifest, audit, freeze, QC) and no number is unsourced.
- [ ] 1.2 Write the results section from the verified outputs only, quoting the decision exactly. Verify: each quoted number matches `results/final/summary.json` or `metrics.csv` by value.
- [ ] 1.3 Add the citations and CC BY-NC 4.0 license text, acknowledgements and named contributions. Verify: REHAB26 paper, REHAB24-6 record and the personalized similarity link are present where discussed.

## 2. Repository (Dec 11–12)

- [ ] 2.1 Stage only the approved paths and confirm nothing under `data/` or `results/` is staged. Verify: `git diff --cached --name-only` lists only source, tests, README, requirements and the capture protocol.
- [ ] 2.2 Publish the repository to a grader-accessible location. Verify: a clean-session fetch of the link succeeds without login.

## 3. Video and slides (Dec 12)

- [ ] 3.1 Build the team slides on the course template, by hand. Verify: the slide source file lists team authors and no AI-generated deck is used.
- [ ] 3.2 Record a 5–6 minute video: about 1 minute motivation, 2–3 minutes approach and data with one or two input/output examples, 1–2 minutes results. Verify: the recording length is between 5:00 and 6:00 and the demo (if any) finishes within the cap.

## 4. Submission (Dec 13)

- [ ] 4.1 A teammate other than the author checks the code link and the video link as a grader would see them. Verify: the checker signs off in writing with the date.
- [ ] 4.2 Submit the report and video link once in Gradescope, add all members, mark graded pages, and save the receipt. Verify: the receipt is stored in the team's admin folder and shows all members.
