"""Catálogo de cenários e geração de prompts PT-BR para vLLM (Qwen3-14B-AWQ)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from anjo_da_guarda.taxonomy import LABELS, get_label_metadata

REGISTER_INSTRUCTIONS: dict[str, str] = {
    "whatsapp_informal": (
        "Estilo WhatsApp brasileiro informal: use abreviações naturais (vc, pq, tb, to, hj, pra), "
        "às vezes sem acento, tom direto de conversa cotidiana e pontuação imperfeita."
    ),
    "whatsapp_formal_golpe": (
        "Estilo aviso institucional/formal plausível (banco, Correios, INSS, escritório jurídico, "
        "cartório): linguagem educada, senso de urgência moderado e vocabulário realista."
    ),
    "curta_direta": (
        "Mensagens muito curtas e objetivas (de 4 a 14 palavras), como trechos reais enviados em "
        "chat rápido, sem introduções artificiais."
    ),
    "longa_storytelling": (
        "Mensagens mais longas (25 a 60 palavras) com contexto emocional, história elaborada, "
        "justificativas críveis e naturalidade na narrativa brasileira."
    ),
    "ofuscada_evasao": (
        "Mensagens com ofuscação proposital realista usada para escapar de filtros: letras "
        "separadas (p.i.x, c-v-v, s e n h a, g.o.v.b.r) ou leet speak leve (p1x, m4nd4, s3nh4)."
    ),
}

_JSON_ARRAY_RE = re.compile(r"\[.*\]", re.DOTALL)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class ScamScenario:
    """Cenário realista de golpe ou conversa legítima (hard negative)."""

    scenario_id: str
    label: str
    title: str
    description: str
    is_hard_negative: bool
    recommended_registers: tuple[str, ...]
    target_samples: int
    keywords_to_vary: tuple[str, ...]


def load_scenarios(path: str | Path) -> list[ScamScenario]:
    """Carrega e valida o catálogo JSON de cenários."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("O arquivo de cenários deve conter uma lista JSON.")

    scenarios: list[ScamScenario] = []
    seen_ids: set[str] = set()
    valid_labels = set(LABELS)

    for entry in raw:
        sid = str(entry["scenario_id"])
        lbl = str(entry["label"])
        if sid in seen_ids:
            raise ValueError(f"scenario_id duplicado: {sid!r}")
        if lbl not in valid_labels:
            raise ValueError(f"Classe inválida no cenário {sid!r}: {lbl!r}")
        seen_ids.add(sid)

        registers = tuple(str(r) for r in entry.get("recommended_registers", ()))
        for reg in registers:
            if reg not in REGISTER_INSTRUCTIONS:
                raise ValueError(f"Registro desconhecido em {sid!r}: {reg!r}")

        scenarios.append(
            ScamScenario(
                scenario_id=sid,
                label=lbl,
                title=str(entry["title"]),
                description=str(entry["description"]),
                is_hard_negative=bool(entry.get("is_hard_negative", False)),
                recommended_registers=registers or ("whatsapp_informal",),
                target_samples=int(entry.get("target_samples", 200)),
                keywords_to_vary=tuple(str(k) for k in entry.get("keywords_to_vary", ())),
            )
        )
    return scenarios


def build_generation_prompt(
    scenario: ScamScenario,
    register: str,
    n_messages: int = 12,
) -> tuple[str, str]:
    """Constrói `(system_prompt, user_prompt)` otimizado para geração diversa sem PII."""
    if register not in REGISTER_INSTRUCTIONS:
        raise ValueError(
            f"Registro inválido: {register!r}. Opções: {sorted(REGISTER_INSTRUCTIONS)}."
        )
    meta = get_label_metadata(scenario.label)

    system_prompt = (
        "Você é um pesquisador brasileiro de segurança digital criando exemplos sintéticos de "
        "treinamento para um detector defensivo de golpes (Anjo da Guarda PT-BR). "
        "Regras obrigatórias:\n"
        "1. Escreva português brasileiro natural e realista, evitando frases robóticas ou repetitivas.\n"
        "2. Varie aberturas, vocabulário, tamanho, estrutura sintática e valores monetários.\n"
        "3. ZERO dados pessoais reais (PII): nunca invente CPFs/CNPJs válidos, cartões reais, "
        "telefones completos reais ou e-mails de provedores reais. Use placeholders como "
        "[CPF], [TELEFONE] ou domínios fictícios (.online/.xyz/.invalid) quando necessário.\n"
        "4. Responda EXCLUSIVAMENTE com um array JSON válido de strings em UTF-8, sem markdown."
    )

    hard_neg_note = (
        "\nIMPORTANTE: Este cenário é um HARD NEGATIVE legítimo (NÃO é golpe). "
        "Use palavras sensíveis em contexto 100% cotidiano, transparente e seguro."
        if scenario.is_hard_negative
        else ""
    )
    hints = (
        f"\nElementos para variar naturalmente (não copie todos na mesma frase): "
        f"{', '.join(scenario.keywords_to_vary)}."
        if scenario.keywords_to_vary
        else ""
    )

    user_prompt = (
        f"Gere exatamente {n_messages} mensagens DIFERENTES em PT-BR para a classe "
        f"{meta.name} ({meta.display_name_pt}).\n"
        f"Cenário: {scenario.title}\n"
        f"Descrição do padrão: {scenario.description}{hard_neg_note}\n"
        f"Registro de escrita: {REGISTER_INSTRUCTIONS[register]}{hints}\n"
        "Não repita começos idênticos entre as mensagens. Retorne somente o array JSON."
    )
    return system_prompt, user_prompt


def parse_generated_messages(raw_output: str) -> list[str]:
    """Extrai uma lista limpa de mensagens de um retorno bruto de LLM."""
    if not raw_output:
        return []
    cleaned = _THINK_BLOCK_RE.sub("", raw_output).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    match = _JSON_ARRAY_RE.search(cleaned)
    candidate = match.group(0) if match else cleaned
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    return [str(item).strip() for item in parsed if isinstance(item, str) and item.strip()]
