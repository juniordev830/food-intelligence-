# API — Os módulos de domínio treinam modelos a partir de dados sintéticos. api.py usa modelos de entrada e ModelStore para servir as previsões.

O serviço carrega artefatos de experimento treinados separadamente. Os modelos de entrada e saída do próprio módulo definem os contratos e as restrições de tamanho.

| Recurso | Comportamento |
| --- | --- |
| `GET /health` | Sinaliza que o serviço está em execução. |
| `GET /ready` | Verifica disponibilidade dos artefatos usados na inferência. |
| `POST /churn/predict` | Calcula a previsão de churn a partir dos atributos fornecidos pelo cliente. |
| `POST /recommendations` | Produz recomendações com base nos produtos informados. |
| `POST /elasticity/simulate` | Simula demanda a partir do produto e dos parâmetros de preço. |

Use os artefatos de dados sintéticos do fluxo de treino para reproduzir os exemplos do README. Os resultados pertencem ao cenário experimental.

Implementação em [src/food_intelligence/api.py](../src/food_intelligence/api.py). [Guia do código](ENGENHARIA_REVERSA.md).
