# Engenharia reversa e estudo — Food Intelligence

## Objetivo e fluxo

Experimentos de churn, recomendação e elasticidade com dados sintéticos. Os módulos de domínio treinam modelos a partir de dados sintéticos. api.py usa modelos de entrada e ModelStore para servir as previsões.

**Tecnologias identificadas** · Python, FastAPI.

**Revisão de referência** · `e8d0e8041098`.

## Mapa do código

| Caminho | Papel de leitura | Símbolos selecionados |
| --- | --- | --- |
| [conftest.py](../conftest.py) | Implementação | `artifacts_dir` |
| [src/food_intelligence/__init__.py](../src/food_intelligence/__init__.py) | Implementação | — |
| [src/food_intelligence/api.py](../src/food_intelligence/api.py) | Implementação | `ChurnRequest`, `ChurnResponse`, `RecommendationRequest`, `RecommendationRequest.normalize_purchased_product_ids`, `RecommendationItem`, `RecommendationResponse`, `ElasticityRequest`, `ElasticityRequest.normalize_product_id`, `ElasticityResponse` |
| [src/food_intelligence/churn.py](../src/food_intelligence/churn.py) | Implementação | `build_model`, `train_churn_model`, `predict_churn_proba`, `risk_level` |
| [src/food_intelligence/config.py](../src/food_intelligence/config.py) | Implementação | — |
| [src/food_intelligence/data_generator.py](../src/food_intelligence/data_generator.py) | Implementação | `generate_dataset`, `save_tables`, `load_tables` |
| [src/food_intelligence/elasticity.py](../src/food_intelligence/elasticity.py) | Implementação | `estimate_elasticities`, `simulate_price_change` |
| [src/food_intelligence/features.py](../src/food_intelligence/features.py) | Implementação | `build_customer_features`, `build_churn_labels` |
| [src/food_intelligence/recommender.py](../src/food_intelligence/recommender.py) | Implementação | `build_similarity`, `recommend` |
| [src/food_intelligence/train.py](../src/food_intelligence/train.py) | Implementação | `atomic_dump`, `reference_date`, `run_pipeline`, `main` |
| [src/food_intelligence/publication.py](../src/food_intelligence/publication.py) | Implementação | `publish_generation`: preparo externo, cópias e recuperação por arquivo |

## Configuração e referências

Ambiente e dependências: [pyproject.toml](../pyproject.toml), [requirements.txt](../requirements.txt).

Referências existentes: [docs/GUIA_DE_VALIDACAO.md](GUIA_DE_VALIDACAO.md), [docs/adr/0001-stack-treino-e-api.md](adr/0001-stack-treino-e-api.md).

Consulte o [contrato HTTP](API.md) para os parâmetros e o significado das respostas.

## Roteiro de estudo e desenvolvimento

1. Comece pelo fluxo descrito acima e localize seus pontos de entrada no mapa. Acompanhe uma entrada válida até a transformação ou a resposta.
2. Abra um teste relacionado ao fluxo e descreva qual regra ele protege. Compare o tratamento esperado para entradas válidas, inválidas e nos limites.
3. Ao adicionar uma regra, determine qual módulo controla o dado e cubra o caso nesse nível. Em seguida, confira o efeito no comando, na API ou na interface de entrada.

**Pergunta de entrevista**

Que separação entre geração, treino e inferência ajuda a impedir vazamento de dados?

## Testes versionados

Arquivos para começar a leitura dos cenários de teste: [test_api.py](../test_api.py), [test_data_generator.py](../test_data_generator.py), [test_models.py](../test_models.py), [tests/test_api_input_validation.py](../tests/test_api_input_validation.py), [tests/test_elasticity_quality.py](../tests/test_elasticity_quality.py), [tests/test_numeric_and_artifact_safety.py](../tests/test_numeric_and_artifact_safety.py).

Os comandos e versões de runtime usados no CI ficam em [.github/workflows/ci.yml](../.github/workflows/ci.yml).

[Voltar ao README](../README.md).
