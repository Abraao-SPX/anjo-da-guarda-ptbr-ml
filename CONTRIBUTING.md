# Contribuindo para o Anjo da Guarda PT-BR

Obrigado por ajudar a fortalecer a detecção de golpes e engenharia social em português brasileiro!

## Como configurar o ambiente local

Recomendamos `uv` com Python 3.10+ (ex.: Python 3.12):

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"
```

Para executar também a API FastAPI localmente:

```bash
uv pip install -e ".[dev,api]"
```

## Verificações obrigatórias antes de abrir PR

```bash
ruff check .
ruff format --check .
pytest -v
python scripts/validate_dataset.py --input data/benchmarks/golden_adversarial_ptbr.jsonl --mode benchmark
```

## Convenções de código

- **Nomes de arquivos, classes, funções e variáveis:** em inglês.
- **Comentários, docstrings, documentação e mensagens de UI:** em português brasileiro (`pt-BR`).
- **Estilo e lint:** `ruff` com `line-length = 100`.
- **Segurança:** nunca adicione tokens, chaves de API ou dados pessoais reais (CPF, CNPJ, telefone, e-mail ou nome completo de vítimas).

## Como contribuir com novos cenários ou casos de benchmark

1. **Cenários (`data/scenarios/scam_scenarios_ptbr.json`):** inclua um `scenario_id` único, uma das 13 classes canônicas, descrição objetiva do *modus operandi* e registros de escrita recomendados.
2. **Benchmark adversarial (`data/benchmarks/golden_adversarial_ptbr.jsonl`):** priorize mensagens realistas de WhatsApp (curtas, coloquiais, sem acento, com ofuscação ou *hard negatives* legítimos). **Zero PII** e **zero duplicatas**.
3. Rode `scripts/validate_dataset.py` para garantir conformidade antes do commit.
