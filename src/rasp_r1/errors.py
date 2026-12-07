"""Exception hierarchy for the RASP-R1 DSL."""


class DSLError(Exception):
    """Base class for all DSL errors."""


class ValidationError(DSLError):
    """Raised when an AST node violates a structural or resource constraint."""


class TypeCheckError(DSLError):
    """Raised when a program is not well typed."""