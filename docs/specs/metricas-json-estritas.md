# Publicação de métricas de treinamento

- Se nenhum produto puder ter elasticidade estimada, `elasticity_mean` é `null`, não zero nem `NaN`. Uma estimativa disponível continua sendo um número arredondado, e o schema dos demais campos não muda.
- `metrics.json` e o relatório do terminal emitem JSON padrão. Qualquer outra métrica não finita invalida a publicação do treino: valida-se a serialização antes de substituir os artefatos.
- A geração completa é preparada numa pasta temporária dentro do diretório de artefatos. Se a serialização de qualquer modelo ou a gravação do relatório falhar, nenhum artefato anterior é substituído e o temporário é limpo.
- Somente após a preparação completa, os três modelos e o relatório são publicados em arquivos individuais, com substituição atômica por arquivo. Isso não torna o conjunto todo transacional: interrupção ou falha nessa etapa pode resultar em gerações misturadas. Treine sem leitores ou outros treinos concorrentes e, após uma falha de publicação, refaça o treino completo antes de retomar a API.
- A geração de CSVs sintéticos não faz parte dessa proteção de artefatos.
- Testar com vendas e clientes inteiramente fictícios; o resultado não é aconselhamento comercial, nutricional ou de saúde.
