# Política de Segurança e Privacidade (LGPD)

## Relato Responsável de Vulnerabilidades

Se você encontrar alguma vulnerabilidade de segurança, bypass grave de detecção, exposição acidental de dados pessoais (PII) ou falha na verificação de integridade dos modelos:

1. **Não** abra uma issue pública contendo dados reais de vítimas, credenciais ou exploits detalhados.
2. Envie um relato privado por meio do **GitHub Security Advisories** do repositório `Abraao-SPX/anjo-da-guarda-ptbr-ml`.
3. Inclua passos para reproduzir, impacto estimado e, se possível, sugestão de mitigação.

## Princípios de Privacidade e LGPD (Lei nº 13.709/2018)

- **API Stateless:** A API FastAPI e o Space Gradio não persistem, não logam e **nunca ecoam** o texto original ou higienizado nas respostas HTTP.
- **Cabeçalhos de Não-Cache:** Endpoints de análise enviam `Cache-Control: no-store` e `Pragma: no-cache`.
- **Datasets Zero-PII:** Todos os dados versionados neste repositório e publicados no Hugging Face são sintéticos ou curados sem dados pessoais reais (validados pelo detector `anjo_da_guarda.pii`).
- **Sem Segredos no Código:** `HF_TOKEN` e `ANTIFRAUD_INTERNAL_TOKEN` são lidos exclusivamente de variáveis de ambiente, Colab Secrets ou entrada oculta (`getpass`).

## Integridade de Artefatos

- Antes de carregar modelos ONNX locais, o `AnjoDaGuardaPredictor` verifica o checksum **SHA-256** (quando um arquivo `.sha256` estiver presente) em tempo constante (`hmac.compare_digest`).
- Em caso de divergência de hash (*fail-closed*), a carga do artefato é recusada imediatamente e o serviço registra erro de segurança, operando em fallback heurístico defensivo.

## Uso Ético e Não-Acusatório

O **Anjo da Guarda PT-BR** realiza **triagem probabilística de sinais de risco**. Ele **nunca** deve ser usado para acusar pessoas de forma definitiva, banir contas automaticamente sem revisão humana ou tomar decisões punitivas irreversíveis.
