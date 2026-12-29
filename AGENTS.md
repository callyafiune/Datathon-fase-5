# Desenvolvimento do Copiloto de Suporte

- Escreva documentação, comentários, mensagens da aplicação e commits em português do Brasil. Preserve identificadores de bibliotecas e contratos públicos.
- Prefira o Serena para navegação e edição semântica quando disponível. Use ferramentas locais para operações em arquivos ou na ausência do servidor.
- Use Python 3.11, `uv` e o pacote `src/copiloto`. Mantenha `uv.lock` e `requirements.txt` compatíveis com as dependências de execução.
- Siga [o plano por bloco](docs/plano.md). O agente [orquestrador](.codex/agents/orquestrador.toml) coordena os contratos e a auditoria. Use velocidade padrão na sessão principal, esforço `xhigh` para arquitetura, auditoria e depuração difícil, `high` para pipelines, RAG, segurança, integração e estatística, e `medium` para testes e ajustes simples.
- Registre decisões somente em `DECISOES_LOCAIS.md`. Confira com `git check-ignore -v DECISOES_LOCAIS.md` e, em clones novos, inclua `/DECISOES_LOCAIS.md` em `.git/info/exclude` antes de escrever. Mantenha esse arquivo fora de commits, revisões externas e imagens Docker.
- Proteja chaves, dados pessoais e chamados brutos em logs, erros, rastreamento, relatórios e testes. Use exemplos sintéticos. Verifique a sanitização antes de qualquer requisição ao LLM.

## Verificação por bloco

1. Confira os critérios de aceite do bloco e rode os testes pertinentes. Revise também os arquivos novos, que podem ficar fora de `git diff`.
2. Faça uma revisão adversarial por bloco com `claude --model fable` via `scripts/revisar_bloco.py`. Envie apenas material inspecionado e relevante. Solicite achados reproduzíveis com arquivo, trecho, impacto e teste sugerido.
3. Reproduza os achados, corrija os defeitos confirmados e teste novamente. Registre o tratamento no arquivo local de decisões. Se uma revisão falhar, identifique a pendência e prossiga com as verificações independentes.
4. Antes da entrega, execute `uv run ruff check .`, `uv run ruff format --check .`, `uv run pytest -q`, `git diff --check` e `git diff --cached --check` após preparar os arquivos do bloco. Confira também os relatórios, o MLflow e a API no contêiner conforme o plano.
