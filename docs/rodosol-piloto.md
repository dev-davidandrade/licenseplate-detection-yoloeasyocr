# Piloto RodoSol-ALPR

O script `scripts.evaluate_rodosol` lê o `split.txt` e as anotações de placa do
RodoSol-ALPR. A amostra é aleatória, reproduzível pela semente e equilibrada
entre carro/moto e placa antiga/Mercosul. Cada imagem produz uma linha de OCR
com o recorte anotado e outra com a caixa de maior confiança do detector. Uma
detecção conta como correspondente quando sua interseção sobre união (IoU) com
a caixa anotada é pelo menos 0,5. Ausência de caixa correspondente conta como
erro no resultado ponta a ponta.

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_rodosol `
  --split validation --per-group 25 --seed 42 --crop-mode current `
  --output-dir artifacts\rodosol-pilot
```

Para comparar o recorte inteiro nas mesmas imagens, use `--crop-mode full` e
outro diretório de saída. `--per-group 0` processa a divisão inteira. O arquivo
`details.csv` registra cada amostra, o texto previsto e a confiança. O
`summary.json` apresenta as contagens e taxas por grupo. Esses arquivos ficam
em `artifacts/` e não entram no Git.

## Resultado exploratório, validação, 25 imagens por grupo

| Grupo | Detector IoU ≥ 0,5 | OCR exato em caixa anotada, recorte atual | Ponta a ponta, recorte atual |
| --- | ---: | ---: | ---: |
| Carros, padrão antigo | 25/25 | 14/25 | 10/25 |
| Carros, Mercosul | 24/25 | 4/25 | 3/25 |
| Motos, padrão antigo | 13/25 | 0/25 | 0/25 |
| Motos, Mercosul | 7/25 | 0/25 | 0/25 |
| Total | 69/100 | 18/100 | 13/100 |

Com recorte inteiro, nas mesmas 100 imagens, o OCR em caixas anotadas acertou
11/100 e o fluxo ponta a ponta acertou 5/100. O recorte atual foi melhor nesta
amostra, mas a ausência de acertos em motos exige inspeção das imagens e
experimentos adicionais. Nenhum parâmetro foi escolhido usando a divisão de
teste. Os resultados são exploratórios, pois a amostra é pequena.

Na inspeção de uma moto Mercosul da amostra, os caracteres estavam distribuídos
em duas linhas. O OCR atual retornou apenas quatro caracteres. A separação das
linhas e a ordem de leitura são hipóteses prioritárias para o próximo ensaio.

## Ensaios seguintes na mesma amostra de validação

O modo experimental `two_line` divide recortes estreitos (largura/altura até
1,7) em duas faixas parcialmente sobrepostas, reconhece cada faixa e concatena
as leituras de cima para baixo. Em recortes largos, usa o OCR atual. A decisão
usa apenas a geometria da caixa, sem consultar a placa anotada. Exemplo:

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_rodosol `
  --split validation --per-group 25 --seed 42 --crop-mode two_line `
  --confidence 0.05 --imgsz 1280 --output-dir artifacts\rodosol-combined
```

| Configuração | Caixas corretas, IoU ≥ 0,5 | Placas completas corretas, ponta a ponta |
| --- | ---: | ---: |
| Original: `imgsz=1024`, `conf=0.25`, OCR atual | 69/100 | 13/100 |
| `imgsz=1024`, `conf=0.05`, OCR atual | 75/100 | 13/100 |
| `imgsz=1280`, `conf=0.05`, OCR atual | 82/100 | 13/100 |
| `imgsz=1280`, `conf=0.05`, OCR em duas linhas | 82/100 | 16/100 |

Com o modo de duas linhas e caixas anotadas, o OCR passou de 0/25 para 2/25
nas motos antigas e permaneceu em 0/25 nas Mercosul. Na combinação completa,
acertou 2/25 motos antigas e 1/25 motos Mercosul. A divisão fixa das linhas é
apenas uma prova de conceito. O limiar menor do detector recuperou caixas nesta
amostra, mas a taxa de falsos positivos em cenas sem placa ainda deve ser
medida antes de alterar o aplicativo. O conjunto de teste oficial não foi usado
para escolher essas configurações.

O próximo experimento deve examinar dimensões das placas, erros de OCR e
detecções ausentes antes de ajustar resolução, treino do detector ou reconhecedor.
As imagens de teste oficial e os vídeos externos permanecem para avaliação
posterior da configuração escolhida na validação.

Fonte da base: `dataset/tbFcZE-RodoSol-ALPR/README.txt`; referência bibliográfica
em `dataset/tbFcZE-RodoSol-ALPR/citation.bib`.
