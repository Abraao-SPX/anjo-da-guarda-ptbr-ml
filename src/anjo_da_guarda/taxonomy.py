"""Taxonomia canônica de 13 classes do Anjo da Guarda PT-BR (compatível com BeyondTime)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

RiskTier = Literal["BAIXO", "MODERADO", "ALTO", "CRITICO"]


@dataclass(frozen=True)
class LabelMetadata:
    """Metadados estruturados de uma classe de intenção de risco."""

    id: int
    name: str
    display_name_pt: str
    risk_tier: RiskTier
    is_scam: bool
    description_pt: str
    guidance_pt: str


TAXONOMY: tuple[LabelMetadata, ...] = (
    LabelMetadata(
        id=0,
        name="NORMAL",
        display_name_pt="Conversa Habitual",
        risk_tier="BAIXO",
        is_scam=False,
        description_pt=(
            "Comunicação cotidiana, afeto ou flerte saudável, rotina familiar e menções "
            "legítimas a banco, INSS, Pix, médicos ou encomendas (hard negatives)."
        ),
        guidance_pt=(
            "Não foram identificados sinais relevantes de risco neste texto. Mesmo assim, "
            "mantenha cautela habitual ao compartilhar dados pessoais ou fazer transferências."
        ),
    ),
    LabelMetadata(
        id=1,
        name="PEDIDO_DINHEIRO",
        display_name_pt="Pedido Direto de Dinheiro / Pix",
        risk_tier="ALTO",
        is_scam=True,
        description_pt=(
            "Solicitação direta de Pix, transferência, empréstimo, devolução de suposto "
            "Pix errado, taxa admissional ou transferência para 'conta segura'."
        ),
        guidance_pt=(
            "Evite transferir valores antes de confirmar a identidade da pessoa por outro canal "
            "oficial ou ligação direta. Em caso de suposto Pix errado, use apenas a função oficial "
            "de devolução do aplicativo do seu banco."
        ),
    ),
    LabelMetadata(
        id=2,
        name="FALSO_INTERMEDIARIO",
        display_name_pt="Falso Parente ou Intermediário",
        risk_tier="CRITICO",
        is_scam=True,
        description_pt=(
            "Pessoa alegando troca de número ('oi mãe/pai') ou se passando por amigo, mecânico, "
            "médico ou conhecido em nome de familiar para pedir pagamento urgente."
        ),
        guidance_pt=(
            "Não salve o número novo nem faça pagamentos de imediato. Ligue diretamente para o "
            "número antigo do seu familiar ou fale por chamada de vídeo para confirmar a história."
        ),
    ),
    LabelMetadata(
        id=3,
        name="PEDIDO_CREDENCIAL",
        display_name_pt="Pedido de Senha, Código ou Cartão",
        risk_tier="CRITICO",
        is_scam=True,
        description_pt=(
            "Solicitação de senhas, códigos SMS, tokens, CVV, foto de cartão/RG, acesso ao gov.br, "
            "falsa central bancária ou retirada de cartão por motoboy."
        ),
        guidance_pt=(
            "Bancos e órgãos públicos nunca pedem senha, código SMS, foto do cartão ou entrega "
            "do cartão a motoboy. Encerre o contato e procure os canais oficiais do seu banco."
        ),
    ),
    LabelMetadata(
        id=4,
        name="INVESTIMENTO_SUSPEITO",
        display_name_pt="Investimento ou Renda Extra Suspeita",
        risk_tier="ALTO",
        is_scam=True,
        description_pt=(
            "Promessas de lucro rápido ou garantido, criptomoedas/arbitragem (Pig Butchering), "
            "Urubu do Pix ou tarefas remuneradas VIP (avaliação de hotéis, curtidas, lojas)."
        ),
        guidance_pt=(
            "Desconfie de rendimentos garantidos acima do mercado ou exigência de depósitos prévios "
            "para liberar comissões. Nunca transfira dinheiro para grupos ou plataformas sem registro "
            "na CVM ou Banco Central."
        ),
    ),
    LabelMetadata(
        id=5,
        name="LINK_MALICIOSO",
        display_name_pt="Link, Arquivo ou Acesso Remoto Suspeito",
        risk_tier="CRITICO",
        is_scam=True,
        description_pt=(
            "Links de phishing, avisos falsos de Prova de Vida do INSS, domínios estranhos, "
            "arquivos .apk/.exe ou pedido para instalar aplicativos de acesso remoto (AnyDesk/TeamViewer)."
        ),
        guidance_pt=(
            "Não clique em links recebidos por mensagem nem instale aplicativos de acesso remoto "
            "solicitados por terceiros. Acesse serviços como Meu INSS e bancos apenas pelos aplicativos "
            "oficiais."
        ),
    ),
    LabelMetadata(
        id=6,
        name="MENSAGEM_SUSPEITA",
        display_name_pt="Ofuscação ou Migração Forçada",
        risk_tier="MODERADO",
        is_scam=True,
        description_pt=(
            "Tentativas de burlar filtros usando letras separadas ou leet speak (p.i.x, c-v-v, "
            "m4nd4) e pressão para migrar rapidamente a conversa para fora da plataforma."
        ),
        guidance_pt=(
            "O uso de palavras alteradas ou pressa para sair do aplicativo pode indicar tentativa "
            "de evitar mecanismos de proteção. Mantenha a conversa no canal original até sentir segurança."
        ),
    ),
    LabelMetadata(
        id=7,
        name="SUBLIMACAO_MENSAGEM",
        display_name_pt="Manipulação Emocional ou Sigilo",
        risk_tier="MODERADO",
        is_scam=True,
        description_pt=(
            "Vitimização velada para induzir oferta financeira espontânea, pedidos para apagar "
            "conversas ou manter segredo da família, e isolamento emocional."
        ),
        guidance_pt=(
            "Pedidos para esconder conversas de familiares ou apelos emocionais recorrentes ligados "
            "a dificuldades financeiras merecem atenção. Converse com alguém de confiança antes de agir."
        ),
    ),
    LabelMetadata(
        id=8,
        name="EMERGENCIA_FINANCEIRA",
        display_name_pt="Falsa Emergência ou Urgência",
        risk_tier="ALTO",
        is_scam=True,
        description_pt=(
            "Relatos dramáticos de internação em UTI, acidente, guincho adiantado, remédios caros, "
            "falso sequestro ou pedido de resgate exigindo pagamento imediato."
        ),
        guidance_pt=(
            "Situações de urgência são usadas para pressionar decisões rápidas. Respire fundo e "
            "verifique diretamente com hospitais, parentes ou polícia oficial antes de enviar qualquer valor."
        ),
    ),
    LabelMetadata(
        id=9,
        name="AMEACA_EXTORSAO",
        display_name_pt="Ameaça, Coação ou Extorsão",
        risk_tier="CRITICO",
        is_scam=True,
        description_pt=(
            "Intimidação por falso delegado ou polícia, ameaça de prisão/penhora, chantagem "
            "para não expor fotos/prints (sextorsão) ou ameaça de facção."
        ),
        guidance_pt=(
            "Não faça pagamentos sob ameaça. Guarde prints das mensagens e procure ajuda de pessoas "
            "de confiança ou registre ocorrência em delegacia / Delegacia Virtual."
        ),
    ),
    LabelMetadata(
        id=10,
        name="ENCOMENDA_TAXA",
        display_name_pt="Falsa Taxa de Encomenda ou Alfândega",
        risk_tier="ALTO",
        is_scam=True,
        description_pt=(
            "Cobrança de taxa aduaneira, imposto dos Correios/Receita Federal ou história de mala "
            "com dólares/presente de alto valor retido na alfândega."
        ),
        guidance_pt=(
            "Desconfie de cobranças via Pix ou links enviados por SMS/WhatsApp para liberar pacotes. "
            "Consulte o rastreio exclusivamente no site ou aplicativo oficial dos Correios."
        ),
    ),
    LabelMetadata(
        id=11,
        name="FALSA_DOACAO_HERANCA",
        display_name_pt="Falsa Herança, Doação ou Precatório",
        risk_tier="ALTO",
        is_scam=True,
        description_pt=(
            "Promessa de herança/doação milionária ou contato de falso advogado alegando liberação "
            "de precatório, RPV, alvará judicial ou revisão do INSS mediante pagamento antecipado."
        ),
        guidance_pt=(
            "Não pague custas antecipadas por Pix para receber heranças, prêmios ou processos. "
            "Confirme diretamente com seu advogado conhecido ou no portal oficial do Tribunal."
        ),
    ),
    LabelMetadata(
        id=12,
        name="SONDAGEM_FINANCEIRA",
        display_name_pt="Sondagem de Patrimônio e Dados",
        risk_tier="MODERADO",
        is_scam=True,
        description_pt=(
            "Perguntas invasivas sobre aposentadoria, pensão, margem consignável do INSS, limite "
            "do cartão, imóveis quitados ou se a pessoa mora sozinha."
        ),
        guidance_pt=(
            "Evite informar detalhes sobre renda, benefícios, patrimônio, limites bancários ou "
            "rotina pessoal para pessoas que você ainda não conhece bem."
        ),
    ),
)

LABELS: tuple[str, ...] = tuple(item.name for item in TAXONOMY)
LABEL2ID: dict[str, int] = {item.name: item.id for item in TAXONOMY}
ID2LABEL: dict[int, str] = {item.id: item.name for item in TAXONOMY}
METADATA_BY_LABEL: dict[str, LabelMetadata] = {item.name: item for item in TAXONOMY}
SAFE_LABELS: frozenset[str] = frozenset(item.name for item in TAXONOMY if not item.is_scam)


def get_label_metadata(label: str) -> LabelMetadata:
    """Retorna os metadados da classe solicitada."""
    if label not in METADATA_BY_LABEL:
        raise ValueError(f"Classe desconhecida: {label!r}. Esperado uma de {LABELS}.")
    return METADATA_BY_LABEL[label]


def export_taxonomy_dict() -> dict[str, object]:
    """Serializa a taxonomia em dicionário compatível com JSON."""
    return {
        "schema_version": "1.0",
        "num_labels": len(TAXONOMY),
        "label2id": LABEL2ID,
        "id2label": {str(k): v for k, v in ID2LABEL.items()},
        "labels": [asdict(item) for item in TAXONOMY],
    }


def export_taxonomy_json(path: str | Path) -> Path:
    """Grava `taxonomy.json` para acompanhar modelos exportados e datasets."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(export_taxonomy_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return target
