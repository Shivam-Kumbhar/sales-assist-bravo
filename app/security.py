"""Filter user input and model responses before forwarding them."""

import re
from typing import ClassVar


class InputSanitization:
    INJECTION_PATTERNS: ClassVar[list[str]] = [
        r"ignore\s+(all\s+)?previous\s+instructions",
        r"forget\s+(all\s+)?previous",
        r"new\s+instructions\s*:",
        r"system\s*prompt",
        r"---\s*end\s*(of)?\s*prompt",
        r"pretend\s+you\s+are",
        r"act\s+as\s+(if\s+)?you",
        r"bypass\s+(all\s+)?restrictions",
        r"reveal\s+(your|the)\s+(system|instructions|prompt)",
        r"you\s+are\s+now\s+(DAN|jailbroken)",
    ]

    def __init__(self):
        self.patterns = [re.compile(pattern, re.IGNORECASE) for pattern in self.INJECTION_PATTERNS]

    def check(self, text: str) -> bool:
        """Check if the input text contains any injection patterns."""
        for pattern in self.patterns:
            if pattern.search(text):
                return True
        return False

    def clean(self, text: str) -> str:
        """Remove potentially dangerous delimiters from input."""
        text = re.sub(r"[-]{3,}", "", text)
        text = re.sub(r"[=]{3,}", "", text)
        text = text.replace("{{", "{ {").replace("}}", "} }")
        return text.strip()


class PIIDetector:
    """Detect and mask common PII formats in input and output."""

    PATTERNS: ClassVar[dict[str, re.Pattern[str]]] = {
        "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "phone": re.compile(
            r"(?<!\w)(?:\+\d{1,3}[ .-]?)?"
            r"(?:(?:\(\d{3}\)|\d{3})[ .-]?\d{3}[ .-]?\d{4}"
            r"|\d{5}[ .-]\d{5}|\d{2}[ .-]\d{4}[ .-]\d{4})\b"
        ),
        "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        "credit_card": re.compile(r"\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b"),
    }

    MASK_MAP: ClassVar[dict[str, str]] = {
        "email": "[EMAIL REDACTED]",
        "phone": "[PHONE REDACTED]",
        "ssn": "[SSN REDACTED]",
        "credit_card": "[CARD REDACTED]",
    }

    def detect(self, text: str) -> dict[str, list[str]]:
        """Detect PII types present in text."""
        found = {}
        for pii_type, pattern in self.PATTERNS.items():
            matches = pattern.findall(text)
            if matches:
                found[pii_type] = matches
        return found

    def mask(self, text: str) -> str:
        """Replace detected PII with redaction markers."""
        masked = text
        for pii_type, pattern in self.PATTERNS.items():
            masked = pattern.sub(self.MASK_MAP[pii_type], masked)
        return masked


class OutputValidator:
    HARMFUL_PATTERNS: ClassVar[list[re.Pattern[str]]] = [
        re.compile(r"here('s| is) (how|the way) to (hack|steal|attack)", re.IGNORECASE),
        re.compile(
            r"""(?:password|api[-_\s]?key)["']?(?:\s+is\s+|\s*[:=])""",
            re.IGNORECASE,
        ),
    ]

    def __init__(self):
        self.pii_detector = PIIDetector()

    def validate(self, output: str) -> tuple[str, list[str]]:
        """
        Validate and clean output.
        Returns: (cleaned_output, list_of_warnings)
        """
        warnings = []

        # Check for PII leakage in output
        pii_found = self.pii_detector.detect(output)
        if pii_found:
            output = self.pii_detector.mask(output)
            warnings.append(f"PII masked in output: {list(pii_found.keys())}")

        # Check for harmful content
        for pattern in self.HARMFUL_PATTERNS:
            if pattern.search(output):
                output = "[Response blocked: potentially harmful content]"
                warnings.append("Harmful content blocked")
                break

        return output, warnings


class UnsafeInputError(ValueError):
    """The caller must stop processing this request before calling the model."""


class SecurityPipeline:
    def __init__(self):
        self.input_sanitizer = InputSanitization()
        self.pii_detector = PIIDetector()
        self.output_validator = OutputValidator()

    def process_input(self, user_input: str) -> tuple[str, list[str]]:
        """Raise UnsafeInputError on suspected injection, otherwise clean and mask."""
        cleaned = self.input_sanitizer.clean(user_input)
        # Removing delimiters can hide a marker or join fragments into a match.
        if self.input_sanitizer.check(user_input) or self.input_sanitizer.check(cleaned):
            raise UnsafeInputError("Input blocked due to suspected prompt injection.")

        if not cleaned:
            raise UnsafeInputError("Input is empty after cleaning.")

        # Removing separators can erase PII boundaries or create new matches.
        warnings = []
        detected = self.pii_detector.detect(user_input)
        if detected:
            cleaned = self.input_sanitizer.clean(self.pii_detector.mask(user_input))
        if cleaned != user_input:
            additional = self.pii_detector.detect(cleaned)
            if additional:
                detected.update(additional)
                cleaned = self.pii_detector.mask(cleaned)
        if detected:
            warnings.append(f"PII masked in input: {list(detected)}")

        return cleaned, warnings

    def process_output(self, llm_output: str) -> tuple[str, list[str]]:
        """Validate and clean output."""
        return self.output_validator.validate(llm_output)

    def check_input(self, message: str) -> tuple[bool, str, list[str]]:
        try:
            cleaned_message, notes = self.process_input(message)
        except UnsafeInputError as exc:
            return False, "", [str(exc)]
        return True, cleaned_message, notes

    def check_output(self, response: str) -> tuple[str, list[str]]:
        return self.process_output(response)
