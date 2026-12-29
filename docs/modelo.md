# Triagem de chamados em português

O classificador recebe uma mensagem e estima uma das oito intenções da base. O contrato de inferência é o mesmo usado pela API. `carregar_modelo()` devolve um pipeline scikit-learn com `predict`, `predict_proba` e `classes_`. A coluna de cada probabilidade segue a ordem de `classes_`.

## Reprodução

Execute os comandos na raiz do repositório com Python 3.11 e uv.

```powershell
uv sync --frozen
uv run --frozen python -m copiloto.treino
uv run --frozen mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Abra [o MLflow local](http://127.0.0.1:5000), escolha o experimento `triagem-talkex` e localize o identificador `run_id` do [relatório de treino](../relatorios/treino.json). O primeiro treino cria o banco SQLite e grava as métricas mesmo com o painel desligado. Para registrar uma nova execução por HTTP, mantenha o servidor aberto e execute os comandos abaixo em outro terminal PowerShell.

```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
uv run --frozen python -m copiloto.treino
Remove-Item Env:MLFLOW_TRACKING_URI
```

Cada treino concluído atualiza `artefatos/modelo.joblib` e `relatorios/treino.json`. O MLflow recebe parâmetros, métricas e um relatório agregado. O modelo contém o vocabulário de treino e permanece local, inclusive quando o rastreamento usa HTTP. Para consultar um treino anterior, procure `modelo.joblib` e `treino.json` em `artefatos/execucoes/<run_id>/`.

Antes de restaurar o modelo, confira seu SHA-256 e a versão do código vinculada ao mesmo `run_id`. O Joblib referencia a função de normalização pelo nome, portanto alterar o código pode mudar a inferência. O campo `sha256_codigo` resume os bytes concatenados de `dados.py`, `modelo.py` e `treino.py`, nessa ordem. O relatório registra as versões de Python, scikit-learn e MLflow, além do SHA-256 de `uv.lock` quando o arquivo acompanha o código. Use apenas arquivos Joblib de origem confiável, pois a desserialização pode executar código.

## Dados e isolamento

A base [TalkEx Augmented PT-BR](https://huggingface.co/datasets/paulohenriquevn/talkex-augmented-pt-br), de Cauê Cavichioli Leão, Paulo Henrique Vieira Nascimento e Suele Susan Feitosa, tem licença Apache 2.0. A [revisão usada](https://huggingface.co/datasets/paulohenriquevn/talkex-augmented-pt-br/tree/e5744b16cfbd90ec4bdccb61a03f8750fef39728) contém **2.120 conversas sintéticas**. O campo `_synthetic` distingue 1.444 exemplos gerados na ampliação do TalkEx dos 676 herdados da base [Brazilian Customer Service Conversations](https://huggingface.co/datasets/RichardSakaguchiMS/brazilian-customer-service-conversations). O autor dessa base também declara geração por LLM. Assim, `original` no relatório significa que a conversa veio da base anterior.

O treino verifica o SHA-256 definido em [dados.py](../src/copiloto/dados.py) antes de ler `dados/talkex.parquet`. Se o arquivo estiver ausente ou corrompido, baixa a revisão fixa e substitui o cache após conferir a integridade.

1. O diálogo deve começar com `[customer]` após espaços opcionais. Diálogos iniciados pelo atendente são descartados. O recorte termina antes do próximo colchete de abertura ou quebra de linha. A resposta do atendente e os turnos posteriores ficam de fora. A intenção da conversa fornece o rótulo. A origem serve apenas para análise.
2. A normalização uniformiza caixa, acentos, pontuação, espaços e grafias de Wi-Fi. A limpeza registra um único motivo de descarte por linha. Nesta revisão, todas as aberturas e os metadados são válidos. Saem quatro linhas de dois grupos com intenções conflitantes e 87 duplicatas. Sobram 2.029 falas. Excluir essas ambiguidades pode favorecer a avaliação em relação a um canal que as aceite.
3. Com semente 42, a divisão estratificada por intenção reserva 1.217 falas para treino, 406 para teste e dois lotes de 203 para o monitoramento. Os quatro conjuntos são disjuntos. O monitoramento obtém os lotes em `dividir_dados(carregar_dados()).referencia` e `.controle`.
4. O pipeline aprende o vocabulário e os pesos TF-IDF apenas no treino. Usa palavras isoladas e pares consecutivos, frequência sublinear, presença mínima em dois documentos e uma lista curta de termos funcionais. A regressão logística usa `C=5` e até 500 iterações.

## Resultados e limites

A comparação lexical projeta o teste no vocabulário aprendido no treino. Uma extensão com termos inéditos pode continuar parecida nesse espaço. O recorte mede sensibilidade a essa representação e não identifica a origem de paráfrases. Para manter o denominador, cada categoria sem exemplos e sem previsões no recorte recebe F1 zero.

| Avaliação | Exemplos | Acurácia | F1 macro |
| --- | ---: | ---: | ---: |
| Sempre prever a classe majoritária do treino, `elogio` | 406 | 12,81% | 0,0284 |
| Pipeline no teste completo | 406 | 88,42% | 0,8848 |
| Base sintética anterior | 115 | 82,61% | 0,8328 |
| Ampliação sintética do TalkEx | 291 | 90,72% | 0,9068 |
| Teste com similaridade máxima abaixo de 0,8 | 358 | 87,71% | 0,8790 |

O F1 macro dá o mesmo peso a cada intenção. Na matriz do relatório, a lista `classes` ordena tanto as linhas, que indicam o rótulo esperado, quanto as colunas, que representam a previsão. O modelo identificou 49 dos 52 chamados técnicos. Entre os 58 classificados como técnicos, nove pertenciam a outras classes, incluindo seis reclamações. Esse erro pode encaminhar uma reclamação ao fluxo do manual. A verificação de segurança e a busca de evidência continuam necessárias.

## Validação e semelhança entre mensagens

A validação cruzada estratificada usa cinco dobras apenas nas 1.217 falas de treino. Cada dobra reajusta o pipeline completo. O relatório e o MLflow registram a média e o desvio padrão da acurácia e do F1 macro. Todos os recortes mantêm as oito classes no cálculo do F1. Uma classe ausente e sem previsões contribui com zero.

Para verificar se mensagens muito parecidas favorecem o resultado, um segundo TF-IDF usa sequências de três a cinco caracteres normalizados. Ele aprende o vocabulário e as frequências somente no treino. Para cada fala de teste, calcula-se o maior cosseno com as falas de treino. O relatório preserva estatísticas agregadas e nenhuma mensagem.

O limiar exploratório de **0,8** separa as falas com grande sobreposição lexical. Das 406 falas, 48 atingiram ou superaram o limiar. Nas outras 358, a queda do F1 macro foi de 0,0059. Essa análise de sensibilidade mantém o teste completo como avaliação principal. A semelhança lexical pode perder paráfrases, e a base não fornece vínculos entre os exemplos usados na geração e as conversas produzidas. A avaliação mede a classificação de mensagens sintéticas cujo rótulo corresponde à conversa inteira. Antes de aplicar o classificador em produção, avalie uma amostra independente do canal de destino e confira a calibração das probabilidades.
