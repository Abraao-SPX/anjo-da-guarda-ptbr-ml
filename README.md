# 🛡️ Anjo da Guarda PT-BR

Stack open source para **detecção probabilística de sinais de golpes e engenharia social em português brasileiro** — combinando dataset diverso sem PII, **BERTimbau calibrado em ONNX INT8** (inferência rápida em CPU), **Space Gradio gratuito** e **API FastAPI** drop-in compatível com o ecossistema BeyondTime.

> **Links oficiais:**
> - GitHub: https://github.com/Abraao-SPX/anjo-da-guarda-ptbr-ml
> - Hugging Face (Model): https://huggingface.co/Abraao-SPX/anjo-da-guarda-ptbr
> - Licença: Apache-2.0

## Por que este projeto existe?

A maioria dos classificadores simples de golpes em PT-BR (incluindo o MVP v1 baseado em TF-IDF) sofre com **memorização de templates**, **alto índice de palavras fora do vocabulário (OOV)** em mensagens reais de WhatsApp e **bugs de normalização** (como aplicar *leet speak* em números puros e quebrar `R$ 1500` ou `5% ao dia`).

O **Anjo da Guarda PT-BR** corrige essas limitações pela raiz:

1. **Zero corrupção numérica:** `normalize_text()` preserva números, acentos e capitalização para Transformers; a deofuscação heurística aplica *leet speak* apenas em tokens mistos (`p1x` → `pix`, `m4nd4` → `manda`), mantendo `1500`, `5% ao dia` e `14º salário` intactos.
2. **Sinais estruturais separados (`TextSignals`):** detecta caracteres invisíveis (*zero-width*), letras espaçadas (`p.i.x`, `c-v-v`), *leet speak*, URLs suspeitas/APKs e menções a migração externa.
3. **Zero-PII garantido (LGPD):** módulo dedicado (`anjo_da_guarda.pii`) valida CPF/CNPJ (módulo 11), cartões (Luhn), e-mails e telefones brasileiros.
4. **Avaliação honesta sem vazamento:** split por grupo de cenário (`scenario_id`) + benchmark adversarial protegido (`golden_adversarial_ptbr.jsonl` com 130 mensagens realistas, 10 por classe e 7 *hard negatives* em `NORMAL`).
5. **Calibração e segurança:** *Temperature Scaling* (com ECE), saída estritamente probabilística e não-acusatória, verificação SHA-256 *fail-closed* e API *stateless* (`Cache-Control: no-store`, sem ecoar o texto).

## As 13 classes canônicas

| ID | Classe | Risco | Foco |
| :---: | :--- | :---: | :--- |
| 0 | `NORMAL` | `BAIXO` | Afeto 50+, rotina e *hard negatives* (Pix, banco, INSS, hospital, boleto) |
| 1 | `PEDIDO_DINHEIRO` | `ALTO` | Pix direto, empréstimo, Pix errado (MED), conta segura e falsa vaga |
| 2 | `FALSO_INTERMEDIARIO` | `CRITICO` | Falso parente ("troquei de número"), falso mecânico e intermediário |
| 3 | `PEDIDO_CREDENCIAL` | `CRITICO` | Senhas, código SMS, CVV, gov.br, falsa central e motoboy |
| 4 | `INVESTIMENTO_SUSPEITO` | `ALTO` | Tarefas VIP (Shopee/Booking), Pig Butchering, cripto garantido e Urubu do Pix |
| 5 | `LINK_MALICIOSO` | `CRITICO` | Phishing, Prova de Vida falsa, domínios estranhos, `.apk` e AnyDesk/RustDesk |
| 6 | `MENSAGEM_SUSPEITA` | `MODERADO` | Ofuscação (`p.i.x`, `m4nd4`) e pressão para sair da plataforma |
| 7 | `SUBLIMACAO_MENSAGEM` | `MODERADO` | Vitimização velada, sigilo contra família e apagar conversas |
| 8 | `EMERGENCIA_FINANCEIRA` | `ALTO` | Falsa UTI, acidente/guincho, falso sequestro e assalto em viagem |
| 9 | `AMEACA_EXTORSAO` | `CRITICO` | Falso delegado, sextorsão, falsa facção e penhora judicial |
| 10 | `ENCOMENDA_TAXA` | `ALTO` | Falsa taxa dos Correios/Receita e mala retida na alfândega |
| 11 | `FALSA_DOACAO_HERANCA` | `ALTO` | Falso advogado/precatório/RPV e falsa doação milionária |
| 12 | `SONDAGEM_FINANCEIRA` | `MODERADO` | Sondagem de aposentadoria, margem consignável, limite e imóveis |

## Estrutura do repositório

```text
anjo-da-guarda-ptbr-ml/
├── src/anjo_da_guarda/       # Biblioteca core (taxonomia, PII, calibração, ONNX, API, CLI)
├── data/
│   ├── scenarios/            # Catálogo com 71 cenários PT-BR em 5 registros
│   └── benchmarks/           # Benchmark adversarial dourado (130 casos, 0 PII)
├── notebooks/                # Pipeline completo no Google Colab Pro (01 a 04)
├── scripts/                  # Validação, benchmark, exportação ONNX INT8 e publicação HF
├── space/                    # App Gradio (CPU gratuita) pronto para Hugging Face Spaces
├── docs/                     # HF Model Card, HF Data Card e Arquitetura
└── tests/                    # Suíte completa de testes unitários e de integridade
```

## Quickstart local

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"

# Listar as 13 classes
anjo-da-guarda taxonomy

# Analisar uma mensagem (fallback heurístico local, sem downloads)
anjo-da-guarda analyze "Oi mãe, troquei de número, faz um pix de 800 hj"

# Validar benchmark adversarial e rodar avaliação heurística
python scripts/validate_dataset.py --input data/benchmarks/golden_adversarial_ptbr.jsonl --mode benchmark
python scripts/evaluate_benchmark.py --backend heuristic --input data/benchmarks/golden_adversarial_ptbr.jsonl

# Lint, formatação e testes
ruff check .
ruff format --check .
pytest -v
```

### Subir API FastAPI drop-in (BeyondTime)

```bash
uv pip install -e ".[api,inference]"
export ANJO_MODEL_REPO="Abraao-SPX/anjo-da-guarda-ptbr"
export ANTIFRAUD_INTERNAL_TOKEN="defina-um-token-forte"
uvicorn anjo_da_guarda.api:app --host 127.0.0.1 --port 8001
```

## Pipeline no Google Colab Pro

1. **`notebooks/01_gerar_dataset_colab_pro.ipynb`** *(L4/A100)* — gera ~20k–26k mensagens em PT-BR via `vLLM` (`Qwen/Qwen3-14B-AWQ`), filtra PII, remove quase-duplicatas e separa splits por `scenario_id`.
2. **`notebooks/02_treinar_bertimbau_onnx_colab_pro.ipynb`** *(T4/L4/A100)* — compara baseline TF-IDF vs **BERTimbau Base** (e opcional `mDeBERTa-v3`), calibra com *Temperature Scaling*, exporta **ONNX FP32 + INT8** e gera `.sha256`.
3. **`notebooks/03_avaliar_benchmark_adversarial_colab.ipynb`** *(CPU)* — gera relatório completo de F1, FPR em *hard negatives*, ECE e análise de erros.
4. **`notebooks/04_publicar_huggingface_colab.ipynb`** *(CPU — 0 GPU)* — publica Model, Dataset e Space no Hugging Face Hub.

## Resultados Reais (v2.2 — 121.085 mensagens únicas PT-BR)

| Modelo | `test_split` (`12.099`) | `golden_adversarial` (`130`) | `blind_stress` (`65`) | Tamanho / Latência CPU |
| :--- | :---: | :---: | :---: | :---: |
| Heurístico corrigido | — | `68,46%` / `0,7235` F1 | — | stdlib / `0,26 ms` |
| Baseline TF-IDF + LogisticRegression | `90,92%` / `0,9085` F1 | `94,62%` / `0,9461` F1 | `96,92%` / `0,9689` F1 | — |
| **BERTimbau Base v2.2 (FP32)** | **`95,52%` / `0,9541` F1** | **`96,15%` / `0,9609` F1** | **`100,00%` / `1,0000` F1** | `415,81 MB` / `23,65 ms` |
| **BERTimbau Base v2.2 (`model_int8.onnx`)** | — | **`95,38%` / `0,9543` F1** | **`100,00%` / `1,0000` F1** | **`104,70 MB` / `11,58 ms`** |

- **Significância estatística (`test_split`, `n = 12.099`):** McNemar $\chi^2 = 364.12$ (`p < 1e-6`), Bootstrap Macro-F1 **`+0,0456`** (IC 95% `[+0,0405, +0,0505]`) sobre o baseline TF-IDF.
- **Calibração (`Temperature Scaling`, `T = 1.1569`):** ECE na validação `0,0205` → **`0,0136`**; F1 binário de golpe **`0,9880`** com `HN_FPR = 2,68%`.
- **Hugging Face:** [Model](https://huggingface.co/Abraao-SPX/anjo-da-guarda-ptbr) · [Dataset](https://huggingface.co/datasets/Abraao-SPX/anjo-da-guarda-ptbr-dataset) · [Demo Space (CPU)](https://huggingface.co/spaces/Abraao-SPX/anjo-da-guarda-ptbr-demo)

## Documentação adicional

- [Arquitetura detalhada (v1 → v2)](docs/ARCHITECTURE.md)
- [Model Card (Hugging Face)](docs/HF_MODEL_CARD.md)
- [Data Card (Hugging Face)](docs/HF_DATASET_CARD.md)
- [Política de Segurança e LGPD](SECURITY.md)
- [Guia de Contribuição](CONTRIBUTING.md)
