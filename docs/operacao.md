# Operação local e diagnóstico

Execute os comandos a partir da raiz do repositório. Prefira Python 3.11, usado na validação. Para a primeira instalação, reserve acesso ao PyPI e ao Hugging Face. Depois de instalar as dependências e treinar, o processamento local dispensa acesso externo. A experiência interativa do Swagger usa recursos de uma CDN. O teste de rede externa deve usar mensagens sintéticas.

## Com Docker

```powershell
docker compose build treino
docker compose up -d --no-build
docker compose ps -a
docker compose logs treino
```

Os três serviços usam a mesma imagem. O processo `treino` recebe o cache da base, valida a revisão, ajusta o modelo e conclui com código 0. A API e o servidor MLflow aguardam essa conclusão. O cache, o modelo, o SQLite, os registros de artefatos e os relatórios ficam em volumes nomeados. Uma nova execução do serviço de treino gera um novo registro. A API lê o volume de artefatos em modo somente leitura e mantém o modelo na memória até o próximo início.

Abra [Swagger](http://127.0.0.1:8000/docs) e [MLflow](http://127.0.0.1:5000). Confira a saúde após o treino. Os exemplos abaixo usam os contêineres em execução.

```powershell
docker compose exec api python -c "from urllib.request import urlopen; print(urlopen('http://127.0.0.1:8000/saude').read())"
docker compose logs --tail 50 api mlflow
docker compose run --rm --no-deps treino python -m copiloto.drift
docker compose cp treino:/app/relatorios/. ./relatorios-docker
docker compose down
```

O último comando conserva os volumes. O uso de `down -v` remove o histórico local desses volumes. Mantenha o banco da execução nativa separado do banco do Compose. Se as portas estiverem ocupadas, encerre os serviços da outra modalidade ou altere apenas a porta publicada no arquivo Compose.

Para uma instância isolada, use `docker build -t copiloto-suporte:local .` e `docker run --rm -p 127.0.0.1:8000:8000 copiloto-suporte:local`. A imagem treina no primeiro início se não encontrar o modelo. O histórico dessa instância é descartado quando o contêiner é removido.

### Sem acesso à rede

A imagem base `python:3.11.18-slim-bookworm` deve estar disponível no Docker local. Em um terminal POSIX, prepare as distribuições binárias dentro da própria imagem base enquanto houver acesso ao PyPI.

```sh
docker run --rm -v "$PWD:/w" -w /w python:3.11.18-slim-bookworm pip download --require-hashes --only-binary=:all: -r requirements.txt -d pacotes
docker build --network none --build-arg PIP_NO_INDEX=1 -t copiloto-suporte:local .
```

Na máquina com o cache validado pela execução nativa, é possível provar o funcionamento sem rede externa. O exemplo é para um terminal POSIX. A montagem permite ler apenas a base pública e o teste roda no próprio contêiner. Execute o teste quando `docker ps` indicar `healthy`.

```sh
chmod 644 dados/talkex.parquet
docker run -d --network none --name suporte-local -v "$PWD/dados:/app/dados:ro" copiloto-suporte:local
docker exec -i suporte-local python - < scripts/verificar_api.py
docker stop suporte-local
docker rm suporte-local
```

Em Linux, o usuário 10001 do contêiner precisa conseguir atravessar a pasta e ler o arquivo público. O exemplo altera a permissão somente do Parquet público. Se a máquina for compartilhada, use uma cópia dedicada ao teste.

O [complemento do Compose](../compose.sem-rede.yaml) usa o mesmo diretório de pacotes, bloqueia o acesso à rede no treino e monta o cache local de dados somente para leitura. Prepare `dados/talkex.parquet` pelo treino nativo antes de usar este caminho.

```sh
chmod 644 dados/talkex.parquet
docker compose -f compose.yaml -f compose.sem-rede.yaml build treino
docker compose -f compose.yaml -f compose.sem-rede.yaml up -d --no-build
```

O pip exige os hashes das distribuições apontadas em `requirements.txt`. Para renovar esse arquivo depois de atualizar o lock, execute `uv export --frozen --no-dev --no-emit-project --no-annotate --no-header -o requirements.txt`.

Os arquivos `.whl` são opcionais e ignorados pelo Git. Use somente distribuições de confiança compatíveis com o arquivo de dependências. A imagem final recebe o ambiente virtual já instalado, o pacote Python, o manual e o lock. A lista de inclusão do contexto evita copiar chaves, modelos locais e relatórios.

## Sem Docker

```powershell
uv sync --frozen
uv run --frozen python -m copiloto.treino
uv run --frozen python -m copiloto.drift
uv run --frozen uvicorn copiloto.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

Em outro terminal, confira a API e suba o servidor para o banco usado no treino.

```powershell
uv run --frozen python scripts/verificar_api.py
uv run --frozen mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

O verificador envia uma pergunta técnica elegível. Com uma chave configurada, essa verificação usa o provedor e pode ter custo. Os testes do pytest não fazem essa chamada. Para registrar direto por HTTP em vez de abrir o banco após o treino, siga o [procedimento do MLflow](modelo.md).

## Escolha do provedor

- Sem variáveis, a busca extrativa funciona com o manual local. Para demonstrar o LLM, escolha um dos caminhos seguintes.
- Com OpenAI, disponibilize `OPENAI_API_KEY` no ambiente do processo. O Compose lê também um `.env` na raiz, com os nomes de [.env.example](../.env.example). Só o serviço `api` recebe a chave. Na execução nativa, o Python lê o ambiente do terminal, sem carregar esse arquivo por conta própria. Evite imprimir ambientes e a configuração expandida do Compose.
- Para usar um servidor compatível no próprio computador, deixe a chave ausente e defina `LLM_PORTA_LOCAL` e `LLM_MODELO` no terminal da API nativa. O endereço é fixado em `127.0.0.1`. O loopback do contêiner aponta para o próprio contêiner.

Exemplo validável com [llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b9100) e [Qwen2.5-1.5B-Instruct em GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF). O servidor e os pesos são opcionais, instalados separadamente. Com o executável no PATH e o arquivo de pesos no diretório indicado, use dois terminais.

```powershell
llama-server -m qwen2.5-1.5b-instruct-q4_k_m.gguf --host 127.0.0.1 --port 18765 -a qwen-local -c 1536 -np 1 --temp 0
```

```powershell
$env:LLM_PORTA_LOCAL = "18765"
$env:LLM_MODELO = "qwen-local"
uv run --frozen uvicorn copiloto.api:app --no-access-log
```

O modelo precisa aceitar o contrato de saída descrito no [guia do RAG](rag.md). A resposta pode ser recusada mesmo com o provedor disponível.

## Diagnóstico

| Sinal | Primeira verificação |
| --- | --- |
| Erro ao baixar a base | Confira HTTPS e o checksum do cache. O treino rejeita um arquivo divergente. |
| A API não inicia | Confira o diretório de trabalho, o manual, o modelo de confiança, a categoria técnica e a combinação de chave e porta. |
| A API retorna 422 | Use JSON apenas com `texto` de até 1.000 caracteres, incluindo pelo menos uma letra ou número reconhecido pelo normalizador. |
| A API retorna 503 | Confira o provedor, o modelo, as credenciais e o formato estruturado. A API não devolve detalhes internos. |
| Falha interna 500 | Investigue o modelo e a leitura do manual com casos sintéticos em ambiente isolado. |
| O MLflow está vazio | Verifique o banco e o diretório de trabalho. Confira se o treino usou uma URI HTTP. |
| Hash do modelo divergente | Execute treino e drift em sequência no mesmo ambiente e recarregue a API. |

O projeto não inclui processamento automático de incidentes nem fila de atendimento. Os estados de encaminhamento são decisões de roteamento retornadas ao chamador.
