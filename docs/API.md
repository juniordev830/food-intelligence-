# API

A API FastAPI serve previsões a partir dos artefatos gerados pelo treino. Os dados e resultados são sintéticos e experimentais; não use as previsões como decisões comerciais sem validação e revisão de domínio.

Para preparar os artefatos, siga o [Guia de Uso](GUIA_DE_USO.md) e execute `python -m food_intelligence.train`. Inicie o servidor na raiz do projeto com `uvicorn food_intelligence.api:app --reload --port 8000`. A URL base nos exemplos abaixo é `http://127.0.0.1:8000`; a documentação interativa do FastAPI fica em `/docs`.

## `GET /health`

Confirma que o processo da API está respondendo. Não verifica se os modelos foram treinados.

```json
{"status":"ok"}
```

## `GET /ready`

Informa se os três arquivos de artefato necessários estão presentes. `status` será `ready` quando todos existirem e `degraded` quando algum estiver ausente. Essa verificação não executa uma predição.

```json
{
  "status": "degraded",
  "models": {
    "churn_model": false,
    "recommender": false,
    "elasticity": false
  },
  "training_hint": "Modelo ainda não treinado. Rode: python -m food_intelligence.train"
}
```

## `POST /churn/predict`

Recebe os atributos do cliente. Todos os campos são obrigatórios; os campos numéricos devem ser não negativos e finitos.

```bash
curl -X POST http://127.0.0.1:8000/churn/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "recency_days": 10,
    "frequency_90d": 4,
    "monetary_90d": 1500.0,
    "avg_order_value": 375.0,
    "n_categories": 3,
    "tenure_days": 400
  }'
```

A resposta contém `churn_probability` entre 0 e 1, `risk_level` (`baixo` abaixo de 0,3; `médio` de 0,3 até antes de 0,6; `alto` a partir de 0,6) e `will_churn` (`true` a partir de 0,5). Os limites de risco e de `will_churn` são independentes.

## `POST /recommendations`

Recebe de 1 a 500 IDs de produtos já comprados. Espaços nas extremidades são removidos; IDs vazios ou com mais de 100 caracteres são rejeitados. `top_n` é opcional (padrão `5`, mínimo `1`, máximo `20`).

```bash
curl -X POST http://127.0.0.1:8000/recommendations \
  -H 'Content-Type: application/json' \
  -d '{"purchased_product_ids":["P000"],"top_n":3}'
```

Retorna até `top_n` itens, cada um com `product_id` e `score`. A lista pode ser vazia se não houver similaridade positiva; não inclui os produtos já comprados. Empates são ordenados pelo ID do produto.

## `POST /elasticity/simulate`

Simula a alteração de preço para um produto com elasticidade estimada. `product_id` deve conter de 1 a 100 caracteres; preços e quantidade devem ser positivos e finitos. Espaços nas extremidades do ID são removidos.

```bash
curl -X POST http://127.0.0.1:8000/elasticity/simulate \
  -H 'Content-Type: application/json' \
  -d '{
    "product_id": "P000",
    "current_price": 10.0,
    "new_price": 11.0,
    "current_quantity": 100.0
  }'
```

A resposta contém `product_id`, `elasticity`, `classification` (`elástica` quando o valor absoluto da elasticidade é maior que 1; caso contrário, `inelástica`), `predicted_quantity` e `revenue_change_pct`. A quantidade e a variação de receita são estimativas do modelo experimental.

## Erros comuns

| Código | Quando ocorre |
| --- | --- |
| `422` | Corpo inválido ou valores fora dos limites definidos para os campos. |
| `404` | Um ID enviado em `/recommendations` não existe no catálogo, ou o produto não tem elasticidade estimada. |
| `503` | O artefato necessário está ausente ou temporariamente indisponível para leitura. Treine os modelos e tente novamente. |

Os contratos completos de entrada e saída estão definidos pelos modelos Pydantic em [src/food_intelligence/api.py](../src/food_intelligence/api.py). Para conhecer os módulos e suas limitações, consulte o [Guia do código](ENGENHARIA_REVERSA.md).
