# Plano de entrega do Copiloto de Suporte

O classificador decide a categoria localmente. O chat usa o mesmo modelo e só consulta o LLM para um chamado técnico seguro com evidência no manual. O monitoramento compara lotes fora do fluxo de atendimento.

## Blocos e critérios de aceite

Os módulos abaixo pertencem a `src/copiloto/`. Cada bloco passa pela [revisão adversarial](../AGENTS.md#verificação-por-bloco). Os critérios descrevem o que verificar e não atestam execução.

| Bloco | Dependências | Critério de aceite e evidência |
| --- | --- | --- |
| 00 · Arquitetura | — | Conferir os contratos de entrada, o destino dos artefatos e a fronteira com o provedor. Identificar quem pode acionar o LLM e como testar uma recusa sem rede. |
| 01 · Dados, modelo e MLflow | 00 | Em `dados.py`, extrair a primeira fala do cliente da base pública TalkEx em português, sem incluir respostas do atendente. Em `modelo.py` e `treino.py`, usar o alvo `intent`, deduplicar antes da divisão estratificada com semente 42 e reservar teste e lotes de drift. Ajustar o pipeline scikit-learn apenas no treino e registrar acurácia e F1 macro contra a classe majoritária no MLflow local. Consultar parâmetros, revisão dos dados, identificador da execução e hash do modelo no MLflow. Verificar se os artefatos de tracking e os HTMLs omitem chamados brutos. Conferir a predição após recarregar `artefatos/modelo.joblib`. |
| 02 · RAG e guardrails | 00 | Em `rag.py` e `seguranca.py`, carregar `manual/manual.pdf` com `BaseLoader` e `Document` do LangChain. Segmentar por seção e página usando `RecursiveCharacterTextSplitter`. Consultar `InMemoryVectorStore` com `Embeddings` TF-IDF locais. Testar uma resposta fundamentada com página verificável, tentativa de ignorar o manual, falta de evidência, exclusão de nomes, contatos, documentos e texto livre no envio pelo seletor em `llm.py` e falha do provedor. |
| 03 · API integrada | 01, 02 | Em `api.py`, verificar `GET /saude` e os dois POSTs com `{"texto": "..."}`. Rejeitar texto em branco ou acima de 1.000 caracteres sem expor o valor. Conferir a categoria em `/triagem`. Em `/chat`, comprovar com um cliente de teste que apenas a classe `suporte_tecnico` elegível chega ao LLM e que as recusas não geram chamadas externas. |
| 04 · Drift | 01 | Em `drift.py`, comparar a referência com um controle e com dados degradados sob condições reproduzíveis. Abrir `relatorios/drift.html` do Evidently, conferir o sinal de mudança no cenário degradado e explicar os atributos e limiares. Drift de entrada, por si só, não comprova queda de desempenho. |
| 05 · Empacotamento | 03, 04 | Conferir `Dockerfile`, `requirements.txt` e Compose. Construir a imagem, iniciar a API e testar as rotas no contêiner pelo procedimento documentado. Verificar que segredos, chamados e decisões locais ficam fora da imagem. |
| 06 · Governança e apresentação | 05 | No [README](../README.md), documentar reprodução, origem dos dados, arquitetura de nuvem, privacidade antes do LLM, retenção, acesso e limites. Explicar LGPD, avaliação de base legal, papéis do provedor e transferência internacional. Preparar roteiro STAR de até cinco minutos com API, MLflow e HTML de drift. O escopo termina no roteiro. |
| 07 · Auditoria final | 00–06 | Reproduzir os comandos do README, executar as verificações de qualidade, conferir os pareceres de todos os blocos e confrontar métricas e exemplos com os artefatos. Exercitar uma chamada a um LLM real, distinguindo execução local, API externa, teste simulado e verificação pendente. |

## Cobertura da avaliação

| Critério da rubrica | Peso | Blocos |
| --- | ---: | --- |
| Modelagem e rastreamento | 20% | 01, 03 |
| RAG e guardrails | 30% | 02, 03 |
| Observabilidade e validação | 20% | 03, 04 |
| Nuvem e governança | 15% | 02, 05, 06 |
| Engenharia e apresentação | 15% | 05, 06, 07 |
