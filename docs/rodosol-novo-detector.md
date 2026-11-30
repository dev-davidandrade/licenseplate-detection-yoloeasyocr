# Avaliação do detector treinado no RodoSol-ALPR

O checkpoint `best.pt` do treino de 30 épocas foi recebido em um ZIP privado e
extraído localmente como `artifacts/models/rodosol-best.pt`. SHA-256:
`7d8703abee97a1d4cdd15caa7c2d34b35dbca75760686c6e6de19b1c97f03282`.
O treino usou as divisões oficiais (8.000 treino, 4.000 validação, 8.000 teste),
`imgsz=1024`, `batch=8` e semente 42. A execução foi retomada após uma queda:
o `results.csv` preservado contém somente as épocas 13 a 30. Os pesos finais,
parâmetros e gráficos estão no ZIP privado; não publicar os pesos nem a base
sem conferir os termos de uso.

## Comparação exploratória na validação

As mesmas 100 imagens (25 de cada grupo, semente 42), com `imgsz=1024`,
`conf=0.25`, IoU mínimo de 0,5 e o mesmo OCR, foram avaliadas com o detector
original e o novo.

| Detector | Caixas correspondentes | Placas completas, ponta a ponta |
| --- | ---: | ---: |
| Original | 69/100 | 13/100 |
| Treinado no RodoSol | 100/100 | 20/100 |

No modo experimental `two_line`, que separa recortes estreitos em duas faixas,
o modelo novo obteve 23/100 leituras completas na mesma amostra de validação.
Foi um ensaio exploratório pequeno; não constitui uma medida final da técnica.

## Teste oficial reservado

Após fixar `imgsz=1024`, `conf=0.25` e o modo de OCR `current`, o modelo novo
foi avaliado uma vez nas 8.000 imagens da divisão `testing`. O script usa a
caixa de maior confiança e considera correspondência com IoU >= 0,5. Uma
leitura ponta a ponta é correta quando o texto normalizado dessa caixa coincide
com a anotação; detecção incorreta conta como erro.

| Grupo | Imagens | Caixas correspondentes | Placas completas, ponta a ponta |
| --- | ---: | ---: | ---: |
| Carros, padrão antigo | 2.001 | 2.000 | 1.176 |
| Carros, Mercosul | 1.999 | 1.997 | 352 |
| Motos, padrão antigo | 2.000 | 2.000 | 0 |
| Motos, Mercosul | 2.000 | 1.991 | 0 |
| **Total** | **8.000** | **7.988 (99,85%)** | **1.528 (19,10%)** |

O detector localiza quase todas as placas nesse conjunto, mas o OCR atual
limita a leitura completa, especialmente em motos. O resultado no RodoSol não
estabelece desempenho em câmera de portão; os vídeos próprios são uma avaliação
externa, com cenário, distância e iluminação diferentes. A comparação completa
com o detector original no teste ainda não foi feita; a comparação direta acima
usa somente o piloto de validação.

## Reproduzir localmente

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_rodosol `
  --split testing --per-group 0 --seed 42 --crop-mode current `
  --imgsz 1024 --confidence 0.25 `
  --weights artifacts\models\rodosol-best.pt `
  --output-dir artifacts\rodosol-new-test
```

`artifacts/rodosol-new-test/details.csv` guarda as leituras individuais e
`summary.json` guarda as contagens e o hash do checkpoint. Ambos permanecem
fora do Git com os pesos e o dataset.

## Triagem externa em vídeo próprio

No vídeo `VID_20261017_104616.mp4` (1920x1080, cerca de 206 s), foram
amostrados 413 quadros a 2 FPS com `imgsz=1024`, confiança 0,25 e OCR
desativado. O detector novo marcou 53 caixas em 51 quadros; o original marcou
83 caixas em 73 quadros. O tempo médio de detecção relatado pelo script foi
aproximadamente 55 ms por quadro amostrado nos dois casos. O vídeo não possui
rótulos revisados, então mais ou menos caixas não significam maior precisão.
É preciso inspecionar as detecções e anotar uma amostra antes de calcular
verdadeiros positivos, falsos positivos ou taxa de leitura nesse cenário.
