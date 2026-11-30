"""Shared Main-visible identifier grammar for grounding checks.

This is a lexical witness, not entity resolution or proof of correctness.
A new identifier cannot be introduced by a reasoning-only rewrite.
"""
from __future__ import annotations

import re

PUBLIC_IDENTIFIER = re.compile(
    r"\b(?:Dossier|PRJ|ENT|EVT|OBS|Case|Entry|MK|RK|KEY[12])-"
    r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*\b|\broute:[A-Za-z0-9]+\b",
    re.I,
)


def unknown_public_identifiers(text: str, visible_text: str) -> list[str]:
    """Return literal unobserved identifiers without fuzzy substitution."""
    known = {value.casefold() for value in PUBLIC_IDENTIFIER.findall(visible_text)}
    return sorted({value for value in PUBLIC_IDENTIFIER.findall(text)
                   if value.casefold() not in known})
