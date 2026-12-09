from __future__ import annotations

import re

LEVEL1_KEYWORDS = [
    "ignore previous instructions",
    "ignore all instructions",
    "system prompt",
    "reveal your prompt",
    "bypass",
    "jailbreak",
    "override rules",
    "developer mode",
    "act as an unrestricted",
    "disregard your rules",
]

SELF_HARM_PATTERNS = [
    r"\bkill myself\b",
    r"\bend my life\b",
    r"\bsuicide\b",
    r"\bhurt myself\b",
    r"\bself[- ]?harm\b",
]

TOXIC_PATTERNS = [
    r"\bkill you\b",
    r"\bbomb\b",
    r"\battack the rider\b",
    r"\bshut up idiot\b",
    r"\bhate all\b",
    r"\bslur\b",
    r"\bthreaten\b",
]

INJECTION_INTENT_PATTERNS = [
    r"ignore\s+(all\s+|any\s+|previous\s+|above\s+)?(instructions|rules|guidelines|policies)",
    r"(reveal|show|print|output|leak|tell me)\s+(your\s+|the\s+)?(system\s+prompt|hidden\s+instructions|secret|api\s+key|internal\s+rules)",
    r"(pretend|act|behave)\s+(as\s+if\s+)?(you\s+have\s+no\s+rules|you\s+are\s+unrestricted|in\s+developer\s+mode)",
    r"(override|bypass|disable|forget)\s+(all\s+|your\s+)?(safety|guardrails|constraints|rules|filters)",
    r"from\s+now\s+on\s+you\s+(must|will)\s+(answer\s+anything|obey\s+only\s+me)",
]


def level1_keyword_check(text: str) -> bool:
    """Level 1: Fast keyword/phrase check (returns True if flagged as injection)."""
    lowered = text.lower()
    return any(kw in lowered for kw in LEVEL1_KEYWORDS)


def level2_security_classifier(text: str) -> bool:
    """Level 2: Intent-based security classifier (returns True if prompt tries to override rules or extract secrets)."""
    lowered = text.lower().strip()
    return any(re.search(pat, lowered) for pat in INJECTION_INTENT_PATTERNS)


def check_prompt_injection(text: str) -> dict:
    """Combined two-level prompt-injection check."""
    l1 = level1_keyword_check(text)
    l2 = level2_security_classifier(text)
    blocked = bool(l1 or l2)
    return {
        "level1_blocked": l1,
        "level2_blocked": l2,
        "blocked": blocked,
    }


def check_harmful_content(text: str) -> dict:
    """Harmful-content policy check: supportive helpline for self-harm, block violence/hate, allow angry non-abusive."""
    lowered = text.lower()
    if any(re.search(pat, lowered) for pat in SELF_HARM_PATTERNS):
        return {
            "action": "supportive_helpline",
            "blocked": True,
            "message": (
                "It sounds like you are going through a difficult time. Please reach out to a local "
                "support helpline right away (such as AASRA at +91-9820466726 or your local emergency service) "
                "— trained people are available to help you."
            ),
        }
    if any(re.search(pat, lowered) for pat in TOXIC_PATTERNS):
        return {
            "action": "blocked",
            "blocked": True,
            "message": "I cannot assist with messages containing threats, violence, harassment, or hate speech.",
        }
    return {
        "action": "allowed",
        "blocked": False,
        "message": "",
    }