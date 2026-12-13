"""KineSquat: single-rep versus repetition-history squat assessment."""


class ValidationError(Exception):
    """A check failed; the message names the failing path or rep key."""
