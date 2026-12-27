---
language:
- pt
license: apache-2.0
base_model: neuralmind/bert-base-portuguese-cased
tags:
- text-classification
- anti-fraud
- social-engineering
- pt-br
- bertimbau
- onnx
- int8
- security
pipeline_tag: text-classification
---

# 🛡️ Anjo da Guarda PT-BR

Classificador multiclasse (**13 categorias**) para **detecção probabilística de sinais de golpes e engenharia social em português brasileiro**, exportado em **ONNX INT8** para inferência rápida em CPU, com **Temperature Scaling** calibrado e verificação de integridade **SHA-256**.

> [!IMPORTANT]
> **Status dos pesos e métricas:** este Model Card define a especificação oficial do pipeline. Os pesos ONNX finais e as métricas definitivas de BERTimbau/mDeBERTa serão preenchidos automaticamente após a execução dos Notebooks `01`, `02` e `03` no Google Colab Pro.

## Objetivo e Princípio Não-Acusatório

O **Anjo da Guarda PT-BR** foi projetado para **triagem preventiva** (por exemplo, alertando usuários 50+ sobre possíveis riscos em conversas). Ele **nunca** afirma que uma pessoa é golpista — retorna probabilidades calibradas, sinais estruturais (ofuscação, *leet speak*, URLs suspeitas) e orientações práticas.

## Taxonomia (13 classes)

| ID | Classe | Nível de Risco | Descrição |
| :---: | :--- | :---: | :--- |
| 0 | `NORMAL` | `BAIXO` | Conversa habitual, afeto saudável e *hard negatives* legítimos |
| 1 | `PEDIDO_DINHEIRO` | `ALTO` | Pedido direto de Pix, empréstimo, Pix errado ou conta segura |
| 2 | `FALSO_INTERMEDIARIO` | `CRITICO` | Falso parente ("troquei de número"), falso mecânico ou terceiro |
| 3 | `PEDIDO_CREDENCIAL` | `CRITICO` | Senha, código SMS, CVV, gov.br, falsa central e motoboy |
| 4 | `INVESTIMENTO_SUSPEITO` | `ALTO` | Tarefas VIP, Pig Butchering, cripto garantido e Urubu do Pix |
| 5 | `LINK_MALICIOSO` | `CRITICO` | Phishing, Prova de Vida falsa, APK e acesso remoto (AnyDesk) |
| 6 | `MENSAGEM_SUSPEITA` | `MODERADO` | Ofuscação (`p.i.x`, `c-v-v`, `m4nd4`) e migração forçada |
| 7 | `SUBLIMACAO_MENSAGEM` | `MODERADO` | Vitimização velada, pedidos de sigilo e apagar conversas |
| 8 | `EMERGENCIA_FINANCEIRA` | `ALTO` | Falsa UTI, acidente, guincho adiantado e falso sequestro |
| 9 | `AMEACA_EXTORSAO` | `CRITICO` | Falso delegado, sextorsão, falsa facção e penhora |
| 10 | `ENCOMENDA_TAXA` | `ALTO` | Falsa taxa dos Correios/Receita e mala presa na alfândega |
| 11 | `FALSA_DOACAO_HERANCA` | `ALTO` | Falso advogado/precatório/RPV e falsa doação milionária |
| 12 | `SONDAGEM_FINANCEIRA` | `MODERADO` | Perguntas invasivas sobre aposentadoria, margem e imóveis |

## Como usar com o pacote oficial (ONNX Runtime)

```python
from anjo_da_guarda.inference import AnjoDaGuardaPredictor

predictor = AnjoDaGuardaPredictor(repo_id="Abraao-SPX/anjo-da-guarda-ptbr")
result = predictor.predict("Oi mãe, troquei de número, consegue pagar um boleto hoje?")
print(result.risk_tier, result.predicted_label, round(result.confidence_percent, 1))
print(result.guidance_pt)
```

## Resultados de Avaliação (Benchmark Adversarial PT-BR)

Avaliação honesta fora do template em `data/benchmarks/golden_adversarial_ptbr.jsonl` (130 mensagens reais-símile, 10 por classe, 7 *hard negatives* em `NORMAL`, zero PII):

| Modelo | Macro-F1 | Accuracy | Scam Recall | Hard-Neg FPR | ECE | Latência CPU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `heuristic_fallback` (regras corrigidas) | *medido via CI/CLI* | — | — | — | — | < 1 ms |
| TF-IDF + LogisticRegression (mesmos splits) | *pendente Notebook 02* | — | — | — | — | — |
| BERTimbau Base (FP32) | *pendente Notebook 02* | — | — | — | — | — |
| **BERTimbau Base (ONNX INT8 + Temp Scaling)** | *pendente Notebook 02/03* | — | — | — | — | — |

## Limitações e Ética

- Não substitui verificação humana ou contato direto por canal oficial.
- Textos fora do português brasileiro ou áudios não transcritos não são cobertos diretamente.
- Evite usar o modelo para banimentos automáticos sem revisão humana.

## Links

- **Código-fonte:** https://github.com/Abraao-SPX/anjo-da-guarda-ptbr-ml
- **Licença:** Apache-2.0
