# cli-entrypoint Specification

## Purpose

Define the single `python -m src` command line that every KineSquat phase plugs into: its four subcommands, their arguments, lazy handler loading and failure reporting.

## Requirements

### Requirement: Single command entry point
The system SHALL expose one command, `python -m src`, run from the project root, with the subcommands `check-public`, `features`, `train` and `evaluate`.

#### Scenario: Help lists all subcommands
- **WHEN** the user runs `python -m src --help`
- **THEN** the output lists all four subcommands and the process exits with status 0

#### Scenario: Help works before later phases exist
- **WHEN** the modules implementing `data`, `features`, `train` or `evaluate` are absent
- **THEN** `python -m src --help` still succeeds

### Requirement: Lazy subcommand dispatch
The system SHALL load a subcommand's implementation only when that subcommand is invoked.

#### Scenario: Unimplemented subcommand invoked
- **WHEN** the user runs a subcommand whose implementation module does not yet exist
- **THEN** the process exits nonzero with a message naming the missing module, and no other subcommand is affected

### Requirement: Subcommand arguments
The system SHALL accept the arguments the plan defines: `check-public --view DEG --pose-source {released,reextract}`; `features --split {pilot,public,final}` with optional `--lock-capture` valid only for `final`; `train` and `evaluate` with none.

#### Scenario: Lock flag on wrong split
- **WHEN** the user runs `features --split public --lock-capture`
- **THEN** the process exits nonzero with an error stating the flag is valid only for the final split

#### Scenario: Unknown pose source
- **WHEN** the user passes a `--pose-source` other than `released` or `reextract`
- **THEN** the process exits nonzero with a usage error

### Requirement: Failure reporting
The system SHALL return a nonzero exit status on validation failure and identify the failing path or rep key in the message.

#### Scenario: Validation failure
- **WHEN** a handler raises a validation error naming a path or rep key
- **THEN** the message printed to stderr contains that path or key and the exit status is nonzero
