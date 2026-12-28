"""Deterministic checks for high-risk support requests."""

import re


_BILLING_CONTEXT = re.compile(
    r"\b(?:bill(?:ing)?|invoice|checkout|charge|charged|payment|transaction|amount|total|price|tax|fee)\b"
    r"|₹|\b(?:rs\.?|inr)\b",
    re.IGNORECASE,
)
_BILLING_MISMATCH = re.compile(
    r"\b(?:difference|discrepancy|mismatch|incorrect|wrong|overcharg\w*|remaining|extra|"
    r"charged twice|money\s+back|amount\s+back)\b",
    re.IGNORECASE,
)


def is_billing_dispute(message: str) -> bool:
    """Detect a billing discrepancy that must not trigger an automated return/refund."""
    return bool(_BILLING_CONTEXT.search(message) and _BILLING_MISMATCH.search(message))