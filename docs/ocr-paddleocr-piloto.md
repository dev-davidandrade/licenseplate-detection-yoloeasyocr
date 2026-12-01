# Piloto de OCR alternativo no RodoSol-ALPR

O detector treinado no RodoSol localizou 7.988/8.000 placas do teste oficial,
mas o pipeline com EasyOCR leu apenas 1.528/8.000 placas completas. Por isso,
o próximo experimento isola o reconhecimento de caracteres. **As configurações
de OCR foram examinadas apenas na validação**, sem usar o teste para selecionar
parâmetros.

Foi avaliado o reconhecedor de linhas `PP-OCRv5_mobile_rec` do PaddleOCR 3.5.0,
em CPU, sem retreinamento. O recorte de uma linha remove 25% do topo e 5% das
laterais. Recortes com largura/altura até 1,7 são separados em duas faixas,
com as leituras concatenadas de cima para baixo. A decisão usa apenas a
geometria do recorte, sem consultar o grupo anotado. O texto passa pela mesma
normalização estrutural de placas brasileiras usada no EasyOCR.

## Validação exploratória, 100 imagens por grupo

As 400 imagens foram amostradas com semente 42. Acerto significa coincidência
exata do texto normalizado com a placa anotada. A comparação principal usa as
caixas produzidas pelo novo YOLO nas mesmas imagens.

| Grupo | EasyOCR, duas linhas | PaddleOCR, caixas do YOLO |
| --- | ---: | ---: |
| Carros, padrão antigo | 63/100 | 88/100 |
| Carros, Mercosul | 31/100 | 83/100 |
| Motos, padrão antigo | 4/100 | 56/100 |
| Motos, Mercosul | 0/100 | 35/100 |
| **Total** | **98/400 (24,5%)** | **262/400 (65,5%)** |

Em caixas anotadas, PaddleOCR acertou 260/400 e EasyOCR 99/400. PaddleOCR
levou em média 0,056 s por recorte detectado nesta máquina; o valor inclui as
duas inferências em recortes estreitos, mas não inclui YOLO, leitura do vídeo ou
interface. Medições de tempo feitas com cargas concorrentes não representam
latência garantida de produção.

O resultado sugere que trocar o reconhecedor tem mais potencial imediato que
novo treinamento do detector. Ainda é necessário avaliar mais imagens de
validação, inspecionar erros e medir o pipeline em vídeos com rótulos revisados.
O site continua usando EasyOCR até que uma integração opcional e a avaliação
externa sejam verificadas.

## Reproduzir o experimento

O PaddleOCR fica em um ambiente separado, dentro de `artifacts/`, para não
alterar as dependências da aplicação:

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_rodosol `
  --split validation --per-group 100 --seed 42 --crop-mode two_line `
  --imgsz 1024 --confidence 0.25 `
  --weights artifacts\models\rodosol-best.pt `
  --output-dir artifacts\rodosol-new-two-line-400

.\.venv\Scripts\python.exe -m venv artifacts\paddle-env
uv pip install --python artifacts\paddle-env\Scripts\python.exe `
  paddleocr==3.5.0 paddlepaddle==3.2.0 opencv-python==5.1.0.95
artifacts\paddle-env\Scripts\python.exe -m scripts.evaluate_paddleocr `
  --per-group 100 --seed 42 `
  --detector-details artifacts\rodosol-new-two-line-400\details.csv `
  --output-dir artifacts\paddleocr-detector-validation-400
```

O modelo público de reconhecimento é baixado na primeira execução. O arquivo
`details.csv` do YOLO precisa ter a coluna `detected_box`, produzida pela versão
atual de `scripts.evaluate_rodosol`. O avaliador grava leituras por imagem,
acertos por grupo e tempo por recorte. Pesos, recortes e saídas ficam fora do
Git. Documentação do modelo e da API:
https://www.paddleocr.ai/latest/en/version3.x/module_usage/text_recognition.html

## Ensaio histórico no vídeo distante

O reconhecedor foi aplicado às caixas exportadas pelos dois detectores no
mesmo vídeo 1080p, amostrado a 2 FPS. O script
`scripts/evaluate_video_paddleocr.py` lê os quadros e caixas do CSV de
detecções, usa os mesmos recortes em faixas do ensaio acima e grava as leituras
em `artifacts/`.

| Detector | Caixas | Texto não vazio | Formato brasileiro válido |
| --- | ---: | ---: | ---: |
| Original | 83 | 31 | 1 |
| Treinado no RodoSol | 53 | 35 | 5 |

Inspecionamos os seis recortes que produziram formato válido. As placas
ocupam apenas cerca de 50 a 65 pixels de largura no vídeo original; os
caracteres estão borrados e não foi possível confirmar a transcrição com
segurança. Duas leituras do mesmo carro em quadros próximos inclusive
discordam. O validador também corrige caracteres pelo padrão da placa, o que
pode transformar uma leitura errada numa sequência formalmente válida.
Portanto, **0 acertos foram comprovados** nesse vídeo; isso não significa que
as seis leituras estejam erradas. Esses números não medem acurácia de OCR.

Para medir desempenho externo, precisamos de quadros com placa legível e
texto revisado, idealmente de uma câmera posicionada mais perto do ponto de
passagem. A revisão humana será necessária para estabelecer a referência;
podemos fazer a triagem e apresentar apenas os casos ambíguos para você.

Por decisão de escopo, esse vídeo alto e distante deixa de orientar o
desenvolvimento. Os próximos ensaios externos usarão o vídeo gravado mais
perto dos veículos e, futuramente, uma câmera próxima à entrada.

## Ensaio no vídeo próximo dos veículos

Aplicamos o mesmo `PP-OCRv5_mobile_rec` aos recortes dos dois detectores no
vídeo escolhido, amostrado a 1 FPS e `imgsz=1024`. Nenhum dos sistemas teve
seus parâmetros alterados entre as duas execuções desta comparação.

| Detector | Caixas | Texto não vazio | Formato brasileiro válido |
| --- | ---: | ---: | ---: |
| Original | 118 | 85 | 41 |
| Treinado no RodoSol | 78 | 58 | 41 |

Cada detector produziu texto com formato válido em 40 quadros. Há 35 quadros
em comum; em 31 deles, os textos normalizados são idênticos. A inspeção
inicial de oito recortes sem contexto sugeriu falsos positivos, mas a
revisão com o veículo visível mostrou que dois deles eram placas reais.
Outro veículo recebeu leituras diferentes em quadros próximos. Por isso,
**41 sequências válidas não são 41 placas corretas** nem uma taxa de acerto.

Esse vídeo oferece recortes maiores que o vídeo alto e distante e passa a
ser o cenário externo de trabalho. O próximo passo é revisar uma amostra de
quadros e criar rótulos de referência para medir acerto de caixa, leitura
exata por quadro e leitura por passagem de veículo. A iluminação de uma
câmera sobre o portão, inclusive infravermelho, continua sem teste.

### Revisão manual piloto das leituras válidas

Agrupamos as 41 sequências com formato válido em 32 passagens candidatas,
usando proximidade temporal e inspeção do veículo. O texto foi conferido
visualmente em 31 passagens; a placa de uma motocicleta foi classificada
como ilegível após revisão com o usuário. Uma hipótese visual foi preservada
apenas como observação, sem servir de rótulo de referência.
Em 29 das 31 passagens revisadas houve ao menos uma leitura exata. Entre as
40 leituras com formato válido dessas passagens, 34 coincidiram com o texto
revisado. As seis leituras erradas pertencem a três passagens; numa delas,
quadros posteriores produziram uma leitura correta. Dois veículos aparecem
no mesmo quadro e foram contados separadamente.

**Esta é uma amostra selecionada a partir das saídas do OCR**, não uma
estimativa de precisão ou revocação do sistema no vídeo inteiro. Passagens
sem sequência válida, caixas perdidas e veículos sem detecção ainda precisam
ser anotados. Os rótulos individuais, imagens e placas ficam apenas em
`artifacts/video-own/review-near/`, fora do Git, para preservar os dados
do vídeo próprio.

A triagem posterior de todos os quadros amostrados identificou também uma
placa detectada com texto inválido e uma placa de caminhão perdida pelo
detector novo. O protocolo e as contagens por passagem estão em
`docs/video-passage-pilot.md`.
