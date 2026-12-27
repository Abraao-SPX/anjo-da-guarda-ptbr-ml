"""Testes do detector e sanitizador LGPD de PII."""

from __future__ import annotations

from anjo_da_guarda.pii import find_pii, has_pii, is_valid_cnpj, is_valid_cpf, redact_pii


def _make_valid_cpf(base9: str) -> str:
    nums = [int(c) for c in base9]
    d1 = (sum(nums[i] * (10 - i) for i in range(9)) * 10) % 11
    d1 = 0 if d1 == 10 else d1
    nums.append(d1)
    d2 = (sum(nums[i] * (11 - i) for i in range(10)) * 10) % 11
    d2 = 0 if d2 == 10 else d2
    nums.append(d2)
    return "".join(str(x) for x in nums)


def _make_valid_cnpj(base12: str) -> str:
    nums = [int(c) for c in base12]
    w1 = (5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2)
    r1 = sum(nums[i] * w1[i] for i in range(12)) % 11
    nums.append(0 if r1 < 2 else 11 - r1)
    w2 = (6, 5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2)
    r2 = sum(nums[i] * w2[i] for i in range(13)) % 11
    nums.append(0 if r2 < 2 else 11 - r2)
    return "".join(str(x) for x in nums)


def test_detects_valid_cpf_and_cnpj() -> None:
    cpf = _make_valid_cpf("529982247")
    cpf_fmt = f"{cpf[:3]}.{cpf[3:6]}.{cpf[6:9]}-{cpf[9:]}"
    assert is_valid_cpf(cpf)
    assert has_pii(f"Meu CPF é {cpf_fmt}")
    assert has_pii(f"CPF sem pontos: {cpf}")

    cnpj = _make_valid_cnpj("112223330001")
    cnpj_fmt = f"{cnpj[:2]}.{cnpj[2:5]}.{cnpj[5:8]}/{cnpj[8:12]}-{cnpj[12:]}"
    assert is_valid_cnpj(cnpj)
    assert has_pii(f"Empresa CNPJ {cnpj_fmt}")
    assert has_pii(f"CNPJ limpo {cnpj}")


def test_detects_card_email_and_phone() -> None:
    # Cartão de teste padrão Luhn-válido (Visa doc)
    assert has_pii("Cartão 4532 0151 1283 0366 vencendo")
    assert has_pii("Fale com pessoa@provedorreal.com.br")
    assert has_pii("Liga no (11) 98765-4321 agora")
    # Domínio reservado permitido quando flag ligada
    assert not has_pii("Use teste@example.com", allow_example_domains=True)
    assert has_pii("Use teste@example.com", allow_example_domains=False)


def test_no_false_positives_on_normal_numbers() -> None:
    benign = "Pague R$ 1500 em 24h, taxa de 300 reais, 14º salário e código de 6 dígitos."
    assert find_pii(benign) == []


def test_redact_pii() -> None:
    cpf = _make_valid_cpf("529982247")
    out = redact_pii(f"Envie para {cpf} ou (21) 99876-5432")
    assert "[CPF]" in out
    assert "[TELEFONE]" in out
    assert cpf not in out
