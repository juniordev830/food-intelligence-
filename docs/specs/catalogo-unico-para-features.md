# Um produto por ID na preparação de atributos

O catálogo funciona como tabela de referência: um mesmo item de pedido não pode ser duplicado pela junção.

- Rejeitar um catálogo com `product_id` repetido antes de agregar, mesmo se as categorias se repetirem.
- Um catálogo válido mantém valores, frequência e ticket calculados por pedido.
- Itens sem correspondência no catálogo ou sem categoria continuam contribuindo com seus valores, mas não contam como categorias conhecidas.
- Não deduplicar itens de pedido nem mudar a janela de observação.
