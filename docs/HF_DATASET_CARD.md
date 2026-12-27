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
- 100K<n<1M
---

# Dataset — Anjo da Guarda PT-BR (v2, 121.085 mensagens únicas)

Dataset curado em português brasileiro para classificação multiclasse (**13 categorias**) de sinais de golpes digitais e engenharia social, acompanhado de **dois benchmarks humanos isolados** (`golden_adversarial_ptbr.jsonl` com 130 casos e `blind_stress_ptbr.jsonl` com 65 casos).

## Política Zero-PII (LGPD)

Nenhum dado real de vítimas foi utilizado. Todos os exemplos passam por verificação automática via `anjo_da_guarda.pii` (validação módulo-11 de CPF/CNPJ, Luhn para cartões, detecção de e-mails e telefones brasileiros).

## Estatísticas Reais (EDA Formal Pós-Deduplicação)

- **Total de mensagens únicas:** **`121.085`** (deduplicadas via MinHash LSH $O(N)$ com `0` colisões contra os benchmarks)
- **Razão de desbalanceamento (max/min):** **`3,60×`** (`NORMAL = 26.369`, golpes entre `7.322` e `8.320` por classe)
- **Hard Negatives em `NORMAL`:** **`20.895`** (**`79,2%`** de `NORMAL`, cobrindo Pix cotidiano, banco, INSS, Detran/IPVA, iFood, FGTS, Correios, hospital, boletos e investimentos educativos)
- **Comprimento (palavras):** `min = 3` | `Q1 = 12,0` | `mediana = 16,0` | `Q3 = 22,0` | `IQR = 10,0` | `P95 = 33,0` | `max = 66` | `média = 17,6` (`1,94%` outliers via Tukey `1.5×IQR`)
- **88 cenários distintos** (`scenarios/scam_scenarios_ptbr.json`) gerados em **5 registros linguísticos** (`whatsapp_informal`: `41.912`, `curta_direta`: `25.925`, `whatsapp_formal_golpe`: `25.324`, `longa_storytelling`: `24.661`, `ofuscada_evasao`: `3.263`)

## Uso

```python
from datasets import load_dataset

ds = load_dataset("Abraao-SPX/anjo-da-guarda-ptbr-dataset")
```

## Licença e Limitações

Licença **Apache-2.0**. Os exemplos sintéticos de treino são gerados via vLLM (`Qwen/Qwen3-14B-AWQ`) com matriz combinatória de prompts (`persona × canal × sabor regional × faixa de tamanho × ângulo`) e seeds únicas por lote; em aplicações produtivas recomenda-se recalibração contínua com dados anonimizados revisados por humanos.
