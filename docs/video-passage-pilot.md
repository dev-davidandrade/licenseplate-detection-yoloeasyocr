# Piloto de avaliação por passagem no vídeo próprio

## Escopo e revisão

O vídeo `Vid 20261017 103632_square.mp4` foi amostrado a 1 quadro por segundo,
com `imgsz=1024` e confiança mínima do detector de 0,25. Foram inspecionados
os 301 quadros amostrados. Os segundos 290 a 300 foram excluídos da avaliação
porque a câmera se move e deixa de mostrar o mesmo cenário. Para este piloto,
uma passagem elegível é um veículo em movimento com a placa inteira visível
em ao menos um dos 290 quadros restantes, com largura aproximada de pelo
menos 50 pixels. Veículos parados ao fundo, placas cortadas pela borda e
placas menores que esse limite não entram no denominador. Cada veículo é
contado uma vez, mesmo que apareça em vários quadros.

Os quadros foram revistos visualmente em uma visão geral da sequência, depois
em recortes das detecções dos dois modelos e em quadros vizinhos quando havia
dúvida. O texto foi marcado `confirmed` somente quando pôde ser lido na
imagem; uma placa de moto ficou `illegible`. O arquivo individual de revisão,
os recortes e o vídeo ficam em `artifacts/video-own/review-near/`, ignorado
pelo Git. A revisão foi feita por uma pessoa, que também viu as sugestões do
OCR. Para um resultado publicável, é recomendável repetir a anotação sem
mostrar as previsões e resolver discordâncias com outra pessoa.

## Resultados do piloto

| Medida | Resultado |
| --- | ---: |
| Passagens elegíveis | 34 |
| Placas com texto confirmado visualmente | 33 |
| Placa ilegível | 1 |
| Passagens com ao menos uma detecção do YOLO novo | 33/34 |
| Passagens legíveis com ao menos uma leitura exata do PaddleOCR | 29/33 |
| Leituras de formato válido e texto confirmado que foram exatas | 34/40 |

Essas são **taxas por passagem para esta gravação e esta amostragem**, não
precisão por caixa, mAP, estimativa para uso noturno ou desempenho de uma
câmera de portão. O detector ainda produz caixas em elementos que não são
placas; não anotamos IoU de todas as caixas para calcular precisão de
detecção. O resultado de OCR depende tanto do detector quanto do recorte.

Os quatro casos sem leitura exata entre as placas legíveis mostram erros
distintos: dois textos de placas detectadas com confusões entre caracteres,
um texto com caractere extra no começo e uma placa traseira de caminhão que
o YOLO novo não detectou. O detector original marcou essa última placa. Em
outro veículo, três quadros tiveram texto incorreto e um quadro posterior
teve o texto exato; essa passagem conta uma vez como sucesso temporal.

O limite de 50 pixels e a escolha deste vídeo foram definidos após exploração,
portanto este piloto serve para diagnosticar o sistema. Um teste final para
o artigo deve fixar previamente câmera, zona de passagem, limiar de tamanho,
frequência de amostragem e política temporal, e então avaliar um vídeo novo.

## Reproduzir as contagens

Com os arquivos locais privados de revisão e os CSVs gerados pelos scripts
de detecção e OCR:

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_video_passages `
  --passages artifacts\video-own\review-near\passages.csv `
  --detections artifacts\video-own\rodosol-new-near-1024\detections.csv `
  --readings artifacts\video-own\rodosol-new-near-paddle\readings.csv `
  --output artifacts\video-own\review-near\passage-summary.json
```

O manifesto associa cada veículo aos quadros revisados; limites horizontais
separam dois veículos presentes no mesmo quadro. O avaliador valida rótulos,
verifica o alinhamento dos CSVs e gera apenas contagens agregadas.

A comparação entre regras concretas de escolha de leitura e confirmação está
em [selecao-temporal-piloto.md](selecao-temporal-piloto.md). A contagem “algum
quadro exato” acima é apenas um limite superior retrospectivo.
