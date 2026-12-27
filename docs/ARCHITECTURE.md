# Arquitetura — Anjo da Guarda PT-BR (v2)

## Evolução em relação ao BeyondTime v1

| Dimensão | BeyondTime v1 (MVP) | Anjo da Guarda PT-BR v2 |
| :--- | :--- | :--- |
| **Dataset** | Templates cartesianos (50k linhas / ~2.956 tokens) | Cenários diversos via vLLM (`Qwen3-14B-AWQ`) em 5 registros PT-BR |
| **Split de avaliação** | `train_test_split` aleatório (vazamento de templates) | `group_stratified_split` por `scenario_id` + benchmark dourado isolado (130 casos) |
| **Pré-processamento** | Leet speak global (corrompia `1500` → `isoo`, `5%` → `s%`) | Normalização preservando números/acentos + sinais auxiliares (`TextSignals`) + leet speak **somente** em tokens mistos |
| **Modelo** | TF-IDF + Regressão Logística (sensível a OOV/gírias) | `neuralmind/bert-base-portuguese-cased` (BERTimbau) + opcional `mDeBERTa-v3` |
| **Calibração** | Probabilidade bruta linear | Temperature Scaling ajustado na validação + métrica ECE |
| **Deploy** | `joblib` (Python/scikit-learn) | **ONNX INT8** em CPU (`onnxruntime`) com verificação SHA-256 *fail-closed* |

## Fluxo Ponta a Ponta

```text
[Catálogo 71 Cenários]
        │
        ▼  (Notebook 01 — Colab Pro L4/A100 + vLLM)
[Geração PT-BR em 5 Registros] ──► [Filtro Zero-PII] ──► [Dedup Exata + Jaccard]
        │
        ▼  (Anti-leakage: exclui golden_adversarial_ptbr.jsonl)
[Group Stratified Split: train / validation / test]
        │
        ▼  (Notebook 02 — Colab Pro T4/L4/A100)
[Baseline TF-IDF] vs [Fine-Tuning BERTimbau + Class Weights + Label Smoothing]
        │
        ▼
[Temperature Scaling (ECE)] ──► [Export ONNX FP32 + INT8 + SHA-256]
        │
        ├──► Hugging Face Hub (Model + Dataset + Space Gradio CPU)
        └──► Microsserviço FastAPI drop-in (/analisar + /v2/analyze)
```

## Compatibilidade Drop-In com o BeyondTime

A API (`src/anjo_da_guarda/api.py`) mantém exatamente:
- As mesmas **13 classes canônicas** (`0..12`).
- O endpoint `POST /analisar` retornando `{"intencao": "...", "certeza_percentual": ...}`.
- Autenticação interna `X-Antifraud-Token` em tempo constante (`hmac.compare_digest`).
- Cabeçalhos `Cache-Control: no-store`, `Pragma: no-cache`, sem ecoar o texto.
- Desativação de `/docs` e `/openapi.json` por padrão em produção.

Adicionalmente, o novo endpoint **`POST /v2/analyze`** expõe `top_k`, `scam_probability`, `risk_tier`, `signals` e orientação prática em PT-BR para enriquecer o Risk Engine em Java.
