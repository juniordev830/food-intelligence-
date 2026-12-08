# Publicação de métricas de treinamento

- Se nenhum produto puder ter elasticidade estimada, `elasticity_mean` é `null`, não zero nem `NaN`. Uma estimativa disponível continua sendo um número arredondado, e o schema dos demais campos não muda.
- `metrics.json` e o relatório do terminal emitem JSON padrão. Qualquer outra métrica não finita invalida a publicação do treino: valida-se a serialização antes de substituir os artefatos.
- O arquivo de métricas, como cada arquivo de modelo, é publicado por substituição de um temporário completo. Isso não torna o conjunto todo transacional.
- Testar com vendas e clientes inteiramente fictícios; o resultado não é aconselhamento comercial, nutricional ou de saúde.
