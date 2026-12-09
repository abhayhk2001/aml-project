# Spec Delta

## Purpose

Define the contents and checks of the graded course submission, so that the report, video, code and data description meet the course rules and the approved-disclosure constraints.

## ADDED Requirements

### Requirement: Report content
The course-template report SHALL cover the use case, manual rep boundaries, public training with the self-recorded test, intended versus observed classes and transitions, pose and label attrition, public model selection, the frozen primary result, the controls, the limitations and the decision as produced. It SHALL state that the experiment measures chronological context on a controlled task and cannot isolate personalization from other information in history.

#### Scenario: Inconclusive result
- **WHEN** the verified decision is inconclusive or no observed gain
- **THEN** the report states that decision with its unmet criteria and does not present the result as a failure of the project

### Requirement: Attribution and licensing
The report SHALL cite the REHAB26 dataset and companion paper, cite REHAB24-6 when discussed, and record the applicable CC BY-NC 4.0 license terms. It SHALL include acknowledgements and named contributions.

#### Scenario: Missing citation
- **WHEN** REHAB24-6 is discussed in the report
- **THEN** it is cited with its record link

### Requirement: Repository staging
Only the approved paths SHALL be published in the code repository: source, tests, README, requirements and the capture protocol. The repository SHALL NOT contain `data/`, `results/`, `.venv/`, Python caches, videos, poses, manifests, identifiable information or individual predictions. The repository link SHALL be valid for a grader without special access.

#### Scenario: Data path in repository
- **WHEN** a staged file path begins with `data/` or `results/`
- **THEN** the staging is refused and the file is removed from the stage

### Requirement: Video constraints
The video SHALL be 5–6 minutes long, use the course template slides made by the team, and contain no AI-generated slides or video. Visuals SHALL come from the pilot or from specifically approved examples. Any demo SHALL fit inside the six-minute cap.

#### Scenario: Unapproved participant image
- **WHEN** a video frame shows a participant who has not given permission for that use
- **THEN** the frame is replaced before submission

### Requirement: Submission
The group SHALL submit the report and the video link once in Gradescope by 11:59 p.m. Central on December 13, 2026. All members SHALL be added, the graded sections marked on pages, and the receipt verified. A teammate other than the author SHALL check every link as a grader would see it.

#### Scenario: Link check
- **WHEN** the code link or video link is opened in a clean session
- **THEN** it loads without login and shows the expected content

### Requirement: Confidential-data description
The submission SHALL describe the confidential data at the level of counts, consent and handling, without identifying participants or including raw data, videos, poses or individual predictions.

#### Scenario: Identifiable detail
- **WHEN** a draft description names a participant or includes a per-person row
- **THEN** it is revised to aggregate counts before submission
