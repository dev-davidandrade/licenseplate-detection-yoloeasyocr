# Piloto de seleção de leituras por passagem

Este experimento usa o mesmo vídeo próprio, manifesto manual e 33 placas com
texto confirmado descritos em [video-passage-pilot.md](video-passage-pilot.md).
O detector é o YOLO treinado com RodoSol (`imgsz=1024`, confiança mínima 0,25),
e o OCR é o PaddleOCR `PP-OCRv5_mobile_rec`. Foram analisados 1 quadro por
segundo. Não houve novo treinamento nem alteração de parâmetros do detector ou
do OCR neste experimento.

## Regras comparadas

Todas as regras só consideram leituras que formam uma placa brasileira válida.
Uma passagem sem leitura válida produz uma rejeição.

| Regra | Seleção |
| --- | --- |
| Primeira válida | Primeira leitura válida em ordem temporal. |
| Melhor qualidade | Leitura do recorte com maior pontuação de tamanho, nitidez e proporção calculada por `plate_crop_quality`. |
| Melhor evidência | Maior produto entre confiança YOLO, confiança OCR e fator de qualidade já usado pelo sistema. |
| Ranking temporal | Agrupa textos iguais e ordena por número de votos, número de leituras brutas exatas e peso acumulado (`TemporalPlateAggregator.candidates`). Em empate de votos, pode escolher um texto visto uma única vez. |
| Dois votos | Primeira placa com duas leituras iguais, intervalo máximo de 3 segundos e ao menos uma leitura bruta exata. Sem esse suporte, rejeita. É uma política causal de confirmação de texto, sem consulta a cadastro. |

As três regras de seleção de “melhor” e o ranking temporal são calculados
**após a passagem**. Portanto, seus números não são latência nem taxa de
abertura de um portão em tempo real. A regra de dois votos pode ser aplicada
quadro a quadro, mas aqui depende da amostragem esparsa e das passagens
associadas manualmente; o rastreamento automático ainda precisa ser avaliado.

## Resultado exploratório

| Medida | Resultado |
| --- | ---: |
| Placas legíveis confirmadas | 33 |
| Passagens com mais de uma leitura de formato válido | 6 |
| Primeira válida, texto exato | 28/33 |
| Melhor qualidade, texto exato | 29/33 |
| Melhor evidência, texto exato | 29/33 |
| Ranking temporal, texto exato | 29/33 |
| Dois votos, decisões emitidas | 2/33 |
| Dois votos, decisões exatas entre as emitidas | 2/2 |
| Algum quadro exato na passagem (limite superior retrospectivo) | 29/33 |

O ganho líquido de um caso vem da passagem `P14`: a primeira leitura tinha
um caractere incorreto, enquanto o recorte selecionado ao final continha o
texto confirmado. Os quatro quadros dessa passagem continham **quatro textos
distintos**; assim, o ranking temporal acertou por desempate de peso, não por
repetição da placa. Na passagem `P05`, a seleção por qualidade trocou uma
leitura incorreta por outra leitura também incorreta. Não houve correção dos
outros três casos sem leitura exata disponível.

Os dois acertos da regra de dois votos não demonstram segurança para abrir
portão: 31 passagens legíveis ficaram sem decisão nesta amostragem, e o vídeo
não inclui uma avaliação de falsos aceites contra um cadastro de placas. O
resultado **não** justifica reduzir o requisito de duas leituras para uma.

Este é o mesmo vídeo usado para explorar os casos difíceis e escolher o
protocolo de revisão. Para o artigo, as regras devem ser fixadas antes de um
vídeo independente, com trajetórias associadas automaticamente e medidas de
falso aceite, rejeição e tempo até decisão.

## Reprodução

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_temporal_selection `
  --video 'videos proprios\Vid 20261017 103632_square.mp4' `
  --passages artifacts\video-own\review-near\passages.csv `
  --detections artifacts\video-own\rodosol-new-near-1024\detections.csv `
  --readings artifacts\video-own\rodosol-new-near-paddle\readings.csv `
  --output-dir artifacts\video-own\review-near
```

O script gera `temporal-selection-summary.json` e
`temporal-selection-passages.csv` na pasta privada `artifacts/`, ignorada pelo
Git. O segundo arquivo contém as placas de referência e as previsões por
passagem. O código e este resumo agregado podem ser versionados sem publicar
o vídeo ou os rótulos individuais.
