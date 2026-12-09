# Proposal

## Why

Phase 5 (plan §8) turns the verified results into the graded course deliverables: a course-template report, a 5–6 minute team video with team-made slides, a public code link and a confidential-data description. Each has course rules (no AI-generated slides or video, Gradescope single group submission, deadline Dec 13 11:59 p.m. Central) that are easy to miss under time pressure.

## What Changes

- Write the course-template report sections: use case, manual rep boundaries, public training and self-recorded test, intended versus observed classes and transitions, pose and label attrition, public model selection, the frozen primary result, controls, limitations, and the negative or inconclusive finding if applicable.
- Cite the REHAB26 dataset and companion paper, REHAB24-6 if discussed, the personalized similarity work where relevant, and record the CC BY-NC 4.0 license terms.
- Stage only approved paths in the code repository (source, tests, README, requirements, capture protocol) and confirm no data, results or identifiers are included.
- Record and produce the 5–6 minute video and team-made slides, then fit any demo inside the cap.
- Check every submitted link as a grader would see it and submit once to Gradescope with all members added.

## Capabilities

### New Capabilities
- `submission-checklist`: the required report sections, citations and licenses, the repository staging rule, video constraints and the final submission and link check.

### Modified Capabilities
None.

## Impact

- Writes the report, slides and video outside the repository. Commits only approved paths.
- Reads `results/final/` and the public `results/public/model/` only through the verified hand-off from `08-run-frozen-evaluation`.
- Sections can be drafted before the final numbers, but no number is quoted until `08-run-frozen-evaluation` verifies it.
