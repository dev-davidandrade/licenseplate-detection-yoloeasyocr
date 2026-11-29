# Treino inicial do detector no Colab

O RodoSol-ALPR traz `split.txt` com as divisões oficiais. O conversor
`scripts.prepare_rodosol_yolo` gera uma classe `license_plate`, usando o
retângulo envolvente dos quatro cantos anotados. As imagens não são copiadas.
O arquivo `data.yaml` usa caminhos absolutos do ambiente onde o conversor roda.
Por isso, execute a conversão novamente após extrair a base no Colab.

O conjunto completo tem 8.000 imagens de treino, 4.000 de validação e 8.000
de teste. O teste fica reservado para a configuração escolhida após comparar
os experimentos de validação. Além dele, os vídeos próprios são uma avaliação
externa de câmera e cenário.

## Preparação no Colab

Selecione um ambiente com GPU. Coloque o ZIP do RodoSol em uma pasta privada do
seu Drive, sem compartilhar a base. Ajuste apenas o caminho do ZIP na célula.
Execute as células em ordem:

```python
import torch
print(torch.__version__, torch.cuda.is_available())
!nvidia-smi
!df -h /content
```

```python
from google.colab import drive
drive.mount('/content/drive')
!git clone --branch codex/rodosol-evaluation https://github.com/dev-davidandrade/licenseplate-detection-yoloeasyocr.git /content/alpr
!pip install -q ultralytics==8.4.177
```

```python
from pathlib import Path
from shutil import copyfile
from zipfile import ZipFile

zip_on_drive = Path('/content/drive/MyDrive/ALPR/tbFcZE-RodoSol-ALPR.zip')
local_zip = Path('/content/rodosol.zip')
copyfile(zip_on_drive, local_zip)
with ZipFile(local_zip) as archive:
    archive.extractall('/content/rodosol')
dataset = next(Path('/content/rodosol').rglob('split.txt')).parent
print(dataset)
```

```python
import sys
sys.path.insert(0, '/content/alpr')
from scripts.prepare_rodosol_yolo import prepare
print(prepare(dataset))
```

Treino inicial com os pesos do projeto. `batch=8` é ponto de partida e pode
ser reduzido se a GPU do Colab ficar sem memória. Guarde a saída completa com
versão da biblioteca, parâmetros e gráficos.

```python
from ultralytics import YOLO

model = YOLO('/content/alpr/backend/weights/weights_best.pt')
result = model.train(
    data=str(dataset / 'data.yaml'),
    epochs=30,
    imgsz=1024,
    batch=8,
    device=0,
    seed=42,
    project='/content/runs',
    name='rodosol-initial',
    save_period=5,
)
```

```python
from shutil import copytree
copytree('/content/runs/rodosol-initial',
         '/content/drive/MyDrive/ALPR/rodosol-initial', dirs_exist_ok=True)
```

Compare o modelo original e o novo na mesma validação e no mesmo limiar de
detecção, com resultados separados por carro/moto e placa antiga/Mercosul.
Depois, avalie uma vez no teste oficial e nos vídeos externos. O OCR será
avaliado separadamente em recortes anotados e em recortes do detector.

Os termos da base limitam seu uso à pesquisa acadêmica não comercial. Cite o
artigo indicado em `citation.bib` e mantenha o ZIP e os pesos derivados em
armazenamento privado.
