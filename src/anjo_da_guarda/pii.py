"""Detector e sanitizador LGPD de PII brasileiro (CPF, CNPJ, cartão, e-mail e telefone)."""

from __future__ import annotations

import re
from dataclasses import dataclass

_CPF_FORMATTED_RE = re.compile(r"(?<!\d)\d{3}\.\d{3}\.\d{3}-\d{2}(?!\d)")
_CNPJ_FORMATTED_RE = re.compile(r"(?<!\d)\d{2}\.\d{3}\.\d{3}/\d{4}-\d{2}(?!\d)")
_DIGITS_11_RE = re.compile(r"(?<!\d)\d{11}(?!\d)")
_DIGITS_14_RE = re.compile(r"(?<!\d)\d{14}(?!\d)")
_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ \-]?){12,18}\d(?!\d)")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_PHONE_BR_RE = re.compile(
    r"(?<!\d)(?:\+55[\s\-]?)?(?:\(\d{2}\)\s?|\b[1-9]{2}[\s\-])9?\d{4}[\s\-]\d{4}(?!\d)"
)

# Domínios reservados RFC 2606 aceitos opcionalmente em exemplos puramente sintéticos
_RESERVED_EXAMPLE_DOMAINS = (
    ".example",
    ".test",
    ".invalid",
    "@example.com",
    "@example.org",
    "@example.net",
)


@dataclass(frozen=True)
class PiiMatch:
    """Ocorrência detectada de possível dado pessoal."""

    kind: str
    value: str
    start: int
    end: int


def is_valid_cpf(digits: str) -> bool:
    """Valida os dígitos verificadores (módulo 11) de um CPF brasileiro."""
    clean = re.sub(r"\D", "", digits)
    if len(clean) != 11 or len(set(clean)) == 1:
        return False
    nums = [int(ch) for ch in clean]
    first_sum = sum(nums[i] * (10 - i) for i in range(9))
    first_digit = (first_sum * 10) % 11
    first_digit = 0 if first_digit == 10 else first_digit
    if nums[9] != first_digit:
        return False

    second_sum = sum(nums[i] * (11 - i) for i in range(10))
    second_digit = (second_sum * 10) % 11
    second_digit = 0 if second_digit == 10 else second_digit
    return nums[10] == second_digit


def is_valid_cnpj(digits: str) -> bool:
    """Valida os dígitos verificadores (módulo 11) de um CNPJ brasileiro."""
    clean = re.sub(r"\D", "", digits)
    if len(clean) != 14 or len(set(clean)) == 1:
        return False
    nums = [int(ch) for ch in clean]
    weights_1 = (5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2)
    weights_2 = (6, 5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2)

    rem_1 = sum(nums[i] * weights_1[i] for i in range(12)) % 11
    check_1 = 0 if rem_1 < 2 else 11 - rem_1
    if nums[12] != check_1:
        return False

    rem_2 = sum(nums[i] * weights_2[i] for i in range(13)) % 11
    check_2 = 0 if rem_2 < 2 else 11 - rem_2
    return nums[13] == check_2


def is_valid_luhn(digits: str) -> bool:
    """Valida número de cartão pelo algoritmo de Luhn."""
    clean = re.sub(r"\D", "", digits)
    if not (13 <= len(clean) <= 19) or len(set(clean)) == 1:
        return False
    total = 0
    reverse_digits = [int(ch) for ch in clean[::-1]]
    for idx, digit in enumerate(reverse_digits):
        if idx % 2 == 1:
            doubled = digit * 2
            total += doubled - 9 if doubled > 9 else doubled
        else:
            total += digit
    return total % 10 == 0


def _overlaps(existing: list[PiiMatch], start: int, end: int) -> bool:
    """Evita registrar matches duplicados sobre o mesmo trecho."""
    return any(not (end <= item.start or start >= item.end) for item in existing)


def find_pii(text: str, *, allow_example_domains: bool = False) -> list[PiiMatch]:
    """Localiza possíveis dados pessoais (CPF, CNPJ, cartão, e-mail e telefone BR)."""
    if not text:
        return []
    matches: list[PiiMatch] = []

    for m in _CNPJ_FORMATTED_RE.finditer(text):
        matches.append(PiiMatch("CNPJ", m.group(0), m.start(), m.end()))

    for m in _CPF_FORMATTED_RE.finditer(text):
        if not _overlaps(matches, m.start(), m.end()):
            matches.append(PiiMatch("CPF", m.group(0), m.start(), m.end()))

    for m in _EMAIL_RE.finditer(text):
        addr = m.group(0).lower()
        if allow_example_domains and any(addr.endswith(dom) for dom in _RESERVED_EXAMPLE_DOMAINS):
            continue
        if not _overlaps(matches, m.start(), m.end()):
            matches.append(PiiMatch("EMAIL", m.group(0), m.start(), m.end()))

    for m in _CARD_CANDIDATE_RE.finditer(text):
        raw = m.group(0)
        clean = re.sub(r"\D", "", raw)
        if not _overlaps(matches, m.start(), m.end()) and is_valid_luhn(clean):
            matches.append(PiiMatch("CARTAO", raw, m.start(), m.end()))

    for m in _DIGITS_14_RE.finditer(text):
        if not _overlaps(matches, m.start(), m.end()) and is_valid_cnpj(m.group(0)):
            matches.append(PiiMatch("CNPJ", m.group(0), m.start(), m.end()))

    for m in _DIGITS_11_RE.finditer(text):
        if not _overlaps(matches, m.start(), m.end()) and is_valid_cpf(m.group(0)):
            matches.append(PiiMatch("CPF", m.group(0), m.start(), m.end()))

    for m in _PHONE_BR_RE.finditer(text):
        if not _overlaps(matches, m.start(), m.end()):
            matches.append(PiiMatch("TELEFONE", m.group(0), m.start(), m.end()))

    matches.sort(key=lambda item: item.start)
    return matches


def has_pii(text: str, *, allow_example_domains: bool = False) -> bool:
    """Retorna True se o texto contiver possível PII detectável."""
    return bool(find_pii(text, allow_example_domains=allow_example_domains))


def redact_pii(text: str, *, allow_example_domains: bool = False) -> str:
    """Substitui ocorrências de PII por placeholders seguros (ex.: `[CPF]`, `[TELEFONE]`)."""
    matches = find_pii(text, allow_example_domains=allow_example_domains)
    if not matches:
        return text
    result = text
    for match in reversed(matches):
        result = result[: match.start] + f"[{match.kind}]" + result[match.end :]
    return result
