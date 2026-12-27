---
language:
- pt
license: apache-2.0
task_categories:
- text-classification
tags:
- anti-fraud
- social-engineering
- pt-br
- synthetic
- privacy-preserving
- lgpd
size_categories:
- 10K<n<100K
---

# Dataset — Anjo da Guarda PT-BR

Dataset curado em português brasileiro para classificação multiclasse (**13 categorias**) de sinais de golpes digitais e engenharia social, acompanhado do benchmark adversarial humano **`golden_adversarial_ptbr.jsonl`**.

## Política Zero-PII (LGPD)

Nenhum dado real de vítimas foi utilizado. Todos os exemplos passam por verificação automática via `anjo_da_guarda.pii` (validação módulo-11 de CPF/CNPJ, Luhn para cartões, detecção de e-mails e telefones brasileiros).

## Estrutura e Anti-Leakage

- **Catálogo de cenários (`scenarios/scam_scenarios_ptbr.json`):** 71 cenários distintos cobrindo golpes atuais no Brasil (Pix errado/MED, troca de número, falsa central, motoboy, falso advogado/precatório, Prova de Vida INSS, tarefas VIP, Pig Butchering, sextorsão, falsa facção e ofuscação).
- **5 registros linguísticos:** `whatsapp_informal`, `whatsapp_formal_golpe`, `curta_direta`, `longa_storytelling` e `ofuscada_evasao`.
- **Hard Negatives em `NORMAL`:** menções legítimas a Pix, banco, INSS, hospital, Correios, senha e boleto para reduzir falsos positivos.
- **Deduplicação:** remoção exata por fingerprint normalizado e de quase-duplicatas por Jaccard de n-gramas de caracteres.
- **Split por grupo (`scenario_id`):** cenários inteiros são separados entre `train`, `validation` e `test` para impedir vazamento de templates.
- **Benchmark dourado protegido (`benchmarks/golden_adversarial_ptbr.jsonl`):** 130 mensagens (10 por classe, 7 *hard negatives* em `NORMAL`), garantidamente excluídas do treino.

## Uso

```python
from datasets import load_dataset

ds = load_dataset("Abraao-SPX/anjo-da-guarda-ptbr-dataset")
```

## Licença e Limitações

Licença **Apache-2.0**. Os exemplos sintéticos de treino são gerados via vLLM (`Qwen/Qwen3-14B-AWQ`) sob cenários controlados; em aplicações produtivas recomenda-se recalibração contínua com dados anonimizados revisados por humanos.
