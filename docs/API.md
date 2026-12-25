# API — Food Intelligence

A API serve previsões de modelos treinados separadamente. Os exemplos usam dados sintéticos e os resultados são experimentais; não os use para decisões comerciais reais sem validação e revisão de domínio.

## Executar localmente

Treine os modelos e inicie o servidor na raiz do repositório:

```bash
python -m food_intelligence.train
uvicorn food_intelligence.api:app --reload --host 127.0.0.1 --port 8000
```

A documentação interativa do FastAPI fica em <http://127.0.0.1:8000/docs>.

## Disponibilidade

`GET /health` confirma que o processo está respondendo:

```json
{"status":"ok"}
```

`GET /ready` tenta carregar os três artefatos necessários para as previsões. O estado é `ready` somente quando todos podem ser lidos; arquivos ausentes ou inválidos resultam em `degraded`, e `training_hint` indica como treinar os modelos. O carregamento prepara o cache que será usado pelas próximas previsões.

## Previsão de churn

`POST /churn/predict` recebe os atributos do cliente. Campos numéricos devem ser finitos e não negativos.

```bash
curl -sS http://127.0.0.1:8000/churn/predict \
  -H 'Content-Type: application/json' \
  -d '{"recency_days":10,"frequency_90d":4,"monetary_90d":1500,"avg_order_value":375,"n_categories":3,"tenure_days":400}'
```

A resposta contém `churn_probability` entre 0 e 1, `risk_level` (`baixo`, `médio` ou `alto`) e `will_churn` (limiar de 0,5). Os valores dependem do modelo treinado. A probabilidade mantém a precisão retornada pelo modelo para que os limiares de 0,3, 0,5 e 0,6 sejam coerentes com a classificação; arredonde apenas para apresentação.

## Recomendações

`POST /recommendations` aceita de 1 a 500 IDs de produtos já comprados, com até 100 caracteres por ID, e `top_n` opcional entre 1 e 20 (padrão: 5). Espaços ao redor dos IDs são removidos. IDs vazios ou acima do limite retornam `422`.

```bash
curl -sS http://127.0.0.1:8000/recommendations \
  -H 'Content-Type: application/json' \
  -d '{"purchased_product_ids":["P000"],"excluded_product_ids":["P001"],"top_n":3}'
```

O formato da resposta é `{"recommendations":[{"product_id":"...","score":0.0}]}`. A API pode retornar uma lista vazia quando não há candidatos com similaridade positiva; `top_n` é um limite, não uma quantidade garantida. IDs de compras desconhecidos retornam `404`.

Envie a lista opcional `excluded_product_ids` para omitir certos produtos,
por exemplo os temporariamente indisponíveis, sem alterar o modelo. O filtro
vale só para a consulta e é aplicado antes do limite `top_n`. Aceita até 500
IDs com as mesmas regras de texto; IDs de exclusão que não constam no catálogo
são ignorados.

## Simulação de elasticidade

`POST /elasticity/simulate` requer um `product_id` com até 100 caracteres e valores finitos e positivos para `current_price`, `new_price` e `current_quantity`. Espaços ao redor do ID são removidos.

```bash
curl -sS http://127.0.0.1:8000/elasticity/simulate \
  -H 'Content-Type: application/json' \
  -d '{"product_id":"P000","current_price":10,"new_price":11,"current_quantity":100}'
```

A resposta contém `product_id`, `elasticity`, `classification` (`elástica` ou `inelástica`), `predicted_quantity` e `revenue_change_pct`. Produtos sem estimativa retornam `404`.

## Códigos de erro comuns

- `422`: corpo inválido, campo ausente ou valor fora das restrições do endpoint. Quando a validação do corpo falha, a lista `detail` contém localização, tipo e mensagem do erro (sem refletir o valor rejeitado). NaN, infinito e expoentes que excedem a representação numérica também são rejeitados.
- `404`: produto desconhecido ou sem elasticidade estimada.
- `503`: artefato de modelo ausente ou indisponível; treine os modelos e tente novamente.

Implementação em [src/food_intelligence/api.py](../src/food_intelligence/api.py). [Guia do código](ENGENHARIA_REVERSA.md).