# Food Intelligence

**Navegação** · [Objetivos](#objetivos) · [Stack](#stack) · [Configuração local](#configuração-local) · [Código e estudo](docs/ENGENHARIA_REVERSA.md) · [API](docs/API.md)

Plataforma experimental de Machine Learning para analisar dados sintéticos de uma distribuidora B2B de alimentos. O projeto reúne módulos para previsão de churn, recomendação de produtos e análise de elasticidade-preço, além de uma API baseada em FastAPI.

> **Aviso:** os dados são sintéticos e os modelos são demonstrativos. Resultados não devem ser usados para decisões comerciais reais sem validação, avaliação e revisão de domínio.

## Mapa da arquitetura

<!-- mapa-arquitetura: referencia-2026-12-17 -->

O [pipeline de treino](src/food_intelligence/train.py) usa dados sintéticos para preparar artefatos. A [API FastAPI](src/food_intelligence/api.py) os carrega para responder às solicitações, sem treinar modelos a cada chamada.

```mermaid
flowchart TD
  subgraph MAPA["Fluxo do projeto"]
    A("Dados sintéticos<br/>data_generator.py")
    B("Atributos e rótulos<br/>features.py")
    C("Pipeline de treino<br/>train.py")
    D("Churn, recomendação e elasticidade<br/>módulos de domínio")
    S("Preparação, checagem de mudanças e recuperação<br/>publication.py")
    E("Modelos e tabelas treinados<br/>artefatos locais")
    F("ModelStore e endpoints FastAPI<br/>api.py")
    A -->|"prepara CSVs e publica via"| S
    A -->|"fornece tabelas a"| B
    A -->|"fornece dados ao"| C
    B -->|"prepara entradas para"| C
    C -->|"chama os"| D
    C -->|"serializa a geração completa"| S
    S -->|"publica modelos por arquivo"| E
    F -->|"carrega"| E
  end
  classDef card fill:#f1f3ff,stroke:#8b80ad,color:#222440
  classDef output fill:#e6f4ea,stroke:#82a993,color:#20362b
  class A,B,C,D,S,E card
  class F output
  style MAPA fill:#e4e8fb,stroke:#9b8cba,color:#232642
```

## Objetivos

- Gerar um conjunto de dados sintéticos reproduzível para experimentos.
- Preparar atributos para análise de clientes e produtos.
- Explorar modelos de churn, recomendação e elasticidade-preço.
- Expor funcionalidades selecionadas por uma API.
- Manter testes automatizados para reduzir regressões.

## Stack

- Python 3.10+
- FastAPI
- Pydantic
- pytest
- Dependências de análise e Machine Learning declaradas em `requirements.txt` e `pyproject.toml`

## Configuração local

```bash
python -m venv .venv
```

Ative o ambiente:

```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# Linux/macOS
source .venv/bin/activate
```

Instale as dependências:

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Testes

```bash
pytest
```

## API

A API está em `src/food_intelligence/api.py`. Depois de instalar o pacote, execute:

```bash
uvicorn food_intelligence.api:app --reload
```

A documentação interativa fica em `http://127.0.0.1:8000/docs`. Os endpoints de predição dependem dos artefatos de modelo treinados; se estiverem ausentes, a API responde HTTP 503 e orienta executar `python -m food_intelligence.train`. O servidor local não publica a API na internet automaticamente.

Em `POST /recommendations`, `top_n` é um limite, não uma quantidade garantida.
A API não inclui produtos sem similaridade positiva; se nenhum for elegível,
retorna `{"recommendations": []}`. Empates na pontuação usam a ordem dos IDs.

Em `POST /churn/predict`, a probabilidade não é arredondada antes de ser
exposta: as faixas de risco e o indicador de churn permanecem coerentes
com os limiares. Erros de validação HTTP 422 não refletem os valores
rejeitados. Carregue somente artefatos Joblib gerados localmente e confiáveis:
a desserialização de arquivos de terceiros pode executar código.

Confirme o módulo de importação e a configuração do projeto caso execute a API a partir de outro diretório.

Para instruções detalhadas, exemplos de chamadas e fluxo de treino, consulte o [Guia de Uso](docs/GUIA_DE_USO.md) e a [decisão de arquitetura](docs/adr/0001-stack-treino-e-api.md).

## Organização do código

- `src/food_intelligence/api.py`: camada HTTP.
- `src/food_intelligence/config.py`: configuração e caminhos.
- `src/food_intelligence/data_generator.py`: geração de dados sintéticos.
- `src/food_intelligence/features.py`: preparação de atributos.
- `src/food_intelligence/churn.py`: experimento de churn.
- `src/food_intelligence/recommender.py`: recomendação de produtos.
- `src/food_intelligence/elasticity.py`: elasticidade-preço; descarta vendas com preços ou quantidades ausentes, não numéricos, infinitos ou não positivos antes do logaritmo. Somente estima produtos com pelo menos 10 observações válidas e variação de preço.
- `src/food_intelligence/train.py`: fluxo de treinamento.
- `tests/` e arquivos `test_*.py` na raiz: testes automatizados.

O treino usa JSON padrão no terminal e em `metrics.json`. Quando nenhum
produto tem elasticidade estimável, a média é `null`; isso não significa
zero. O treino valida as métricas e prepara os três modelos e o relatório
em uma pasta temporária antes de substituir qualquer artefato anterior.
Falhas de serialização ou gravação nessa preparação preservam a geração
anterior e limpam o temporário. Antes da publicação final, o treino copia
os arquivos anteriores e rejeita destinos não regulares. Compara a identidade
e os metadados dos destinos durante a preparação, publicação e checagem final;
se detectar mudança externa, aborta a operação. Se uma substituição falhar,
tenta restaurar apenas os arquivos ainda iguais à versão publicada e remover
os recém-criados que não mudaram. Preserva mudanças externas detectadas.
Se a restauração falhar ou exigir reconciliação, preserva as cópias restantes numa pasta privada
`.recovery-*` e sinaliza o erro. A publicação é atômica por arquivo, não pelo
conjunto: não protege contra queda do processo nem leitores/escritores
concorrentes: verificações de metadados não são bloqueios e não eliminam
condições de corrida entre a checagem e a substituição. Use diretórios confiáveis, execute um treino por vez com a
API parada e refaça o treino completo antes de retomá-la após falha. Os três CSVs sintéticos também são preparados integralmente antes da publicação,
com a mesma recuperação de falhas por arquivo e recusa de destinos não regulares.
Os CSVs são publicados separadamente dos modelos: falhas posteriores de treino
podem deixar CSVs novos com artefatos antigos. Não use a pasta de dados como backup.
Veja os [critérios](docs/specs/metricas-json-estritas.md).

## Reprodutibilidade e qualidade

- Prefira sementes aleatórias configuráveis para geração de dados.
- Separe treino e avaliação para evitar vazamento de dados.
- Compare modelos com métricas adequadas ao problema.
- Documente hipóteses, limitações e versões das dependências.
- Não inclua dados de clientes reais, credenciais ou segredos no Git.

## Próximas melhorias

- Documentar esquemas de entrada/saída dos endpoints.
- Adicionar baseline simples e métricas de avaliação reproduzíveis.
- Expandir a cobertura de testes de contrato da API e os relatórios de avaliação dos modelos.
- Versionar datasets sintéticos e relatórios de experimentos sem incluir artefatos grandes desnecessários.

Projeto de portfólio em desenvolvimento.

## Verificação antes de contribuir

O [guia de validação](docs/GUIA_DE_VALIDACAO.md) descreve o estado do código, as verificações reproduzíveis e os riscos a observar ao revisar novas alterações.

## Código e roteiro de estudo

Que separação entre geração, treino e inferência ajuda a impedir vazamento de dados? O [guia de engenharia reversa](docs/ENGENHARIA_REVERSA.md) reúne o mapa dos módulos e uma pergunta técnica baseada no projeto.

Mantido por [João Junior](https://github.com/juniordev830).
