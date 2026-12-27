---
language:
- pt
license: apache-2.0
base_model: neuralmind/bert-base-portuguese-cased
datasets:
- Abraao-SPX/anjo-da-guarda-ptbr-dataset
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

# 🛡️ Anjo da Guarda PT-BR (v2.2)

Classificador multiclasse (**13 categorias**) para **detecção probabilística de sinais de golpes e engenharia social em português brasileiro**, treinado sobre **121.085 mensagens únicas sem PII**, calibrado com **Temperature Scaling** (`T = 1.1569`) e exportado em **ONNX INT8** (`104,70 MB`, `3,97×` menor que FP32, **`11,58 ms/msg`** em CPU) com verificação de integridade **SHA-256**.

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

## Resultados Reais de Avaliação (v2.2)

Treinado em `NVIDIA A100-SXM4-40GB` (`3` épocas, `LR = 2e-5`, `label_smoothing = 0.0`, `MAX_LENGTH = 192`, `stratified_pool` sobre `96.887` treino / `12.099` validação / `12.099` teste) e avaliado em **dois benchmarks humanos 100% isolados do treino**:

| Modelo | `test_split` (`12.099`) | `golden_adversarial` (`130`) | `blind_stress` (`65`) | Tamanho / Latência CPU |
| :--- | :---: | :---: | :---: | :---: |
| `heuristic_fallback` (regras corrigidas) | — | `68,46%` acc / `0,7235` F1 | — | stdlib / `0,26 ms` |
| Baseline TF-IDF + LogisticRegression | `90,92%` acc / `0,9085` F1 | `94,62%` acc / `0,9461` F1 | `96,92%` acc / `0,9689` F1 | — |
| **BERTimbau Base v2.2 (PyTorch FP32)** | **`95,52%` acc / `0,9541` F1** | **`96,15%` acc / `0,9609` F1** | **`100,00%` acc / `1,0000` F1** | `415,81 MB` / `23,65 ms` |
| **BERTimbau Base v2.2 (`model_int8.onnx`)** | — | **`95,38%` acc / `0,9543` F1** | **`100,00%` acc / `1,0000` F1** | **`104,70 MB` / `11,58 ms`** |

- **Calibração na validação (`12.099`):** `Temperature Scaling (T = 1.1569)` reduziu ECE de `0,0205` → **`0,0136`**; F1 binário de golpe **`0,9880`** com `HN_FPR = 2,68%`.
- **Qualidade do `model_int8.onnx` nos benchmarks isolados:**
  - `golden_adversarial` (`130` casos): classe `NORMAL` com **`1,0000` F1 (`10/10`)**, Precision binária de golpe **`99,08%`**, `HN_FPR = 14,29% (1/7)`.
  - `blind_stress` (`65` casos inéditos): **`100,00%` Accuracy (`65/65`)**, **`1,0000` Macro-F1**, **`0,00%` Hard-Neg FPR (`0/4`)**, Precision binária **`100,00%`**.
- **Significância estatística (McNemar e Bootstrap pareado):**
  - `test_split` (`n = 12.099`) **BERTimbau vs TF-IDF:** `b = 146` vs `c = 703`, $\chi^2 = 364.12$, **`p < 1e-6`**, ganho **`+0,0456` Macro-F1** (IC 95% `[+0,0405, +0,0505]`).
  - `golden + blind` (`n = 195`) **ONNX INT8 vs Heurístico:** `b = 4` vs `c = 63`, $\chi^2 = 50.21$, **`p < 1e-6`**, ganho **`+0,2641` Macro-F1** (IC 95% `[+0,2012, +0,3314]`).
- **Paridade FP32 vs INT8:** `47/50` (`94,0%`) no benchmark adversarial; `3,97×` redução de tamanho (`415,81 MB` → `104,70 MB`).

## Como usar com o pacote oficial (ONNX Runtime em CPU)

```bash
pip install "git+https://github.com/Abraao-SPX/anjo-da-guarda-ptbr-ml.git" onnxruntime tokenizers huggingface_hub numpy
```

```python
from anjo_da_guarda.inference import AnjoDaGuardaPredictor

predictor = AnjoDaGuardaPredictor(repo_id="Abraao-SPX/anjo-da-guarda-ptbr")
result = predictor.predict("Oi mãe, troquei de número, consegue pagar um boleto hoje?")
print(result.risk_tier, result.predicted_label, round(result.confidence_percent, 1))
print(result.guidance_pt)
```

## Limitações e Ética

- Não substitui verificação humana ou contato direto por canal oficial.
- Textos fora do português brasileiro ou áudios não transcritos não são cobertos diretamente.
- Evite usar o modelo para banimentos automáticos sem revisão humana.

## Links

- **Código-fonte:** https://github.com/Abraao-SPX/anjo-da-guarda-ptbr-ml
- **Dataset:** https://huggingface.co/datasets/Abraao-SPX/anjo-da-guarda-ptbr-dataset
- **Demo interativa (Space CPU):** https://huggingface.co/spaces/Abraao-SPX/anjo-da-guarda-ptbr-demo
- **Licença:** Apache-2.0
