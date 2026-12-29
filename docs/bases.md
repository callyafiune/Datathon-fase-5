# Que base permite classificar chamados?

A unidade de análise é a primeira mensagem do cliente. Para aprender a triagem supervisionada, precisamos do relato em texto e de uma categoria conhecida, incluindo suporte técnico. A duração de uma ligação ou o resultado de uma venda não identificam esse assunto.

| Fonte consultada no Kaggle | O que foi possível confirmar | Adequação à triagem |
| --- | --- | --- |
| [Bank Marketing, henriqueyamahata](https://www.kaggle.com/datasets/henriqueyamahata/bank-marketing) | A ficha descreve campanhas por telefone e o alvo binário de adesão ao depósito a prazo. | Sem relato de chamado e categoria de suporte. |
| [Bank Marketing Data Set, tunguz](https://www.kaggle.com/datasets/tunguz/bank-marketing-data-set) | A ficha remete ao estudo de Moro, Cortez e Rita sobre sucesso do telemarketing bancário. | As variáveis de cliente e campanha não fornecem o par mensagem e intenção necessário. |
| [Bank Term Deposit Subscription, dharmik34](https://www.kaggle.com/datasets/dharmik34/bank-term-deposit-subscription) | A consulta de metadados e a listagem de arquivos devolveram HTTP 403. A listagem pública do autor não retornou o conjunto. | Não verificada. O nome sugere adesão a depósitos, mas não permite afirmar quais são as colunas. Não foi usada. |
| [Telemarketing JYB Dataset, aguado](https://www.kaggle.com/datasets/aguado/telemarketing-jyb-dataset) | A ficha descreve contatos de marketing de uma instituição portuguesa e resposta sim ou não à oferta de depósito. | O campo de contato identifica um canal, sem transcrição ou taxonomia de suporte. |

A verificação usou as fichas públicas do Kaggle, inclusive o endpoint de metadados `/api/v1/datasets/view/{autor}/{base}`. O [dicionário do Bank Marketing na UCI](https://archive.ics.uci.edu/dataset/222/bank+marketing) descreve as variáveis e o alvo. As três versões confirmadas servem para estudar adesão a campanhas. Usá-las para simular drift nesta entrega mediria uma população diferente da que chega ao classificador.

## Fonte adotada

O [TalkEx Augmented PT-BR](https://huggingface.co/datasets/paulohenriquevn/talkex-augmented-pt-br) contém 2.120 conversas em português com `text`, `intent` e o indicador de ampliação `_synthetic`. Oito intenções cobrem cancelamento, compra, dúvida sobre produto, dúvida sobre serviço, elogio, reclamação, saudação e suporte técnico.

A aplicação considera a primeira fala do cliente como abertura de um chamado. Trata-se de uma aproximação acadêmica. A [fonte anterior à ampliação](https://huggingface.co/datasets/RichardSakaguchiMS/brazilian-customer-service-conversations) também descreve diálogos sintéticos. A marca “original” indica a procedência dentro desse corpus e não comprova atendimento real. A [ficha do modelo](modelo.md) explica a seleção, a licença, a revisão fixada, a integridade do download e as métricas por origem.
