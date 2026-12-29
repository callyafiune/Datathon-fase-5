# O que acontece quando o canal entrega só a prévia do chamado?

O Evidently sinalizou mudança em **2 de 2 atributos** após o corte e em **0 de 2** no controle. O modelo perdeu 47 acertos líquidos nos 203 chamados do experimento. O primeiro resultado usa apenas contagens do texto. Para medir a perda de acertos, foi preciso consultar também os rótulos reservados.

## Como reproduzir e conferir

Na raiz do projeto, com Python 3.11, execute o treino se ainda não houver um modelo local confiável. Depois rode o monitoramento fora da API.

```powershell
uv run --frozen python -m copiloto.treino
uv run --frozen python -m copiloto.drift
```

1. Abra [controle.html](../relatorios/controle.html) localmente no navegador. O painel **Dataset Drift** indica *NOT detected*.
2. Abra [drift.html](../relatorios/drift.html). O painel indica *detected*. Compare os histogramas de referência e do lote atual nas linhas `caracteres` e `palavras`. A concentração em torno de 20 caracteres é o efeito esperado do corte.
3. Confira [drift.json](../relatorios/drift.json) para ver os valores de p sem o arredondamento da tela, o tamanho do efeito, a revisão dos dados e a comparação de desempenho. O SHA-256 do modelo deve coincidir com o de [treino.json](../relatorios/treino.json) da mesma execução. O Evidently gera novos identificadores internos a cada exportação de HTML.

### Procedência do modelo e publicação

Antes de carregar o Joblib, o comando confere o SHA-256 dos bytes do modelo, o nome do experimento, o formato do identificador de execução e os parâmetros de treino. Ele exige a mesma revisão e o mesmo SHA-256 do TalkEx, semente de divisão, versão do scikit-learn e SHA-256 do código de preparação, modelagem e treino. O carregador da base confere o conteúdo do arquivo local. Em caso de divergência entre modelo, código e relatório, refaça o treino. A seção `origem` do JSON permite localizar a execução no MLflow.

Essa conferência evita misturar artefatos por engano. Use somente um modelo e um relatório de treino de origem confiável. Alguém que substitua ambos pode alterar também os metadados. A garantia de que os lotes ficaram fora do ajuste depende da execução do código de treino registrado. O monitor não reconstrói o conjunto usado por um modelo arbitrário.

Os três resultados são calculados e gravados em uma pasta temporária. Uma falha no cálculo ou na geração do painel preserva a publicação anterior. A substituição final ocorre arquivo por arquivo, com o JSON por último. Se houver interrupção durante essa etapa, execute novamente o monitor antes de usar as saídas.

## Desenho do experimento

Depois da limpeza e deduplicação da [base TalkEx](modelo.md), a divisão estratificada por intenção com semente 42 reserva dois lotes disjuntos de 203 falas cada, separados do treino e do teste. O primeiro é a referência fixa. O segundo serve primeiro como controle intacto e depois como lote degradado. A simulação conserva ordem e rótulos e altera todas as 203 entradas do controle. Um canal hipotético envia só os primeiros 20 caracteres e elimina espaços em branco à direita. A prévia pode terminar no meio de uma palavra. O corte é uma falha simulada, independente do limite de 1.000 caracteres da API.

O Evidently recebe somente o comprimento em caracteres, incluindo espaços e pontuação, e o número de trechos separados por espaços em branco. O script descarta os índices originais antes de gerar os painéis. Não envia textos, rótulos ou previsões ao Evidently. O classificador faz as duas inferências localmente, sem novo ajuste.

| Atributo | Média na referência | Média no controle | D do controle | p do controle | Média após o corte | D após o corte | p após o corte |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Caracteres | 74,79 | 74,71 | 0,079 | 0,555 | 19,83 | 0,980 | 3,41 × 10⁻¹¹² |
| Palavras | 13,93 | 14,00 | 0,064 | 0,801 | 4,23 | 0,970 | 1,83 × 10⁻¹⁰⁸ |

O `DataDriftPreset` aplica o teste bilateral de Kolmogorov–Smirnov (KS) de duas amostras contra a mesma referência. **D** mede a maior distância entre as distribuições acumuladas, de 0 a 1. No corte de 20 caracteres, por exemplo, 100% das prévias e apenas cerca de 2% da referência têm comprimento até esse limite.

O limiar por atributo é **p ≤ 0,0125**. É a correção de Bonferroni para quatro comparações planejadas com nível familiar nominal de 5% (dois atributos em dois cenários). O alerta de lote exige mudança em pelo menos 50% dos atributos, ou seja, basta um deles. A correção admite dependência entre testes. Como as contagens são discretas e têm empates, a calibração clássica do KS para distribuições contínuas é aproximada e pode ser conservadora. Leia o valor de p junto com D. Os dois indicadores de comprimento são correlacionados e podem deixar passar mudanças de assunto ou vocabulário.

## Desempenho nos mesmos chamados

| Métrica | Controle | Após o corte | Diferença (corte − controle) |
| --- | ---: | ---: | ---: |
| Acurácia | 89,16% | 66,01% | −23,15 pontos percentuais |
| F1 macro | 0,8920 | 0,6749 | −0,2171 |

O modelo acertou 181 chamados completos e 134 prévias. Perdeu 52 acertos e ganhou 5. O F1 macro atribui peso igual às oito intenções. Para a variação da acurácia, o intervalo de 95% por bootstrap pareado vai de **−30,05 a −16,75 pontos percentuais**. Calculamos a diferença dos indicadores de acerto em cada par e reamostramos esses 203 valores com reposição 10.000 vezes, com semente 42. Os limites são os percentis 2,5 e 97,5 das médias.

Esse intervalo descreve a variação amostral com modelo e intervenção fixos. A presença de falas sintéticas possivelmente relacionadas limita a hipótese de independência entre pares. O resultado mede uma falha simulada de transmissão. Um alerta de entrada isolado não comprova perda de desempenho nem mudança de conceito, isto é, alteração da relação entre a intenção e a entrada observada. Em operação, confira primeiro o canal e a distribuição de comprimentos. Use rótulos revisados para medir o impacto antes de considerar um novo treino.
