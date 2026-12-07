# Leitura indisponível de artefatos locais

- Quando a leitura de um artefato de modelo local confiável falha por erro de entrada/saída, o endpoint de inferência retorna 503 com mensagem genérica, sem revelar caminho ou detalhes do sistema.
- O endpoint volta a responder normalmente quando o mesmo artefato pode ser lido. Uma leitura malsucedida não preenche o cache.
- Um artefato ausente mantém a orientação de treino. A checagem de presença em /ready e a política de origem dos artefatos não mudam.
