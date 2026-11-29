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

## Treino novo

Execute as duas células seguintes nesta ordem: callback de backup e treino.
Não execute a célula de retomada da seção seguinte se o treino novo ainda
estiver rodando ou já tiver terminado.

Treino inicial com os pesos do projeto. `batch=8` é ponto de partida e pode
ser reduzido se a GPU do Colab ficar sem memória. Guarde a saída completa com
versão da biblioteca, parâmetros e gráficos.

Antes de iniciar um **novo** treino, registre o callback abaixo. Ele copia
`last.pt` e `best.pt` para o Drive ao fim de cada época. O treino que já estiver
executando não recebe callbacks adicionados depois do início. A cópia usa um
arquivo temporário para não substituir um checkpoint íntegro por uma cópia
incompleta. Confirme no Drive que `last.pt` apareceu após a primeira época.

```python
from pathlib import Path
from shutil import copy2

backup_dir = Path('/content/drive/MyDrive/ALPR/rodosol-initial/weights')
backup_dir.mkdir(parents=True, exist_ok=True)

def backup_checkpoint(trainer):
    for source in (trainer.last, trainer.best):
        if not source.exists():
            continue
        destination = backup_dir / source.name
        temporary = backup_dir / f'{source.name}.part'
        try:
            copy2(source, temporary)
            temporary.replace(destination)
            print(f'Checkpoint no Drive: {destination}')
        except OSError as exc:
            print(f'Falha ao copiar {source.name} para o Drive: {exc}')
```

```python
from ultralytics import YOLO

model = YOLO('/content/alpr/backend/weights/weights_best.pt')
model.add_callback('on_model_save', backup_checkpoint)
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

## Somente se a sessão cair durante o treino

Se o treino parar antes de completar as 30 épocas, refaça a preparação até
gerar o `data.yaml` no novo runtime. Execute novamente a célula do callback
acima, mas **não** execute a célula de treino novo. Em vez dela, execute esta:

```python
from ultralytics import YOLO

checkpoint = backup_dir / 'last.pt'
assert checkpoint.exists(), f'Checkpoint ausente: {checkpoint}'
model = YOLO(str(checkpoint))
model.add_callback('on_model_save', backup_checkpoint)
result = model.train(resume=True, data=str(dataset / 'data.yaml'), device=0)
```

`resume=True` restaura a época, o otimizador e a programação da taxa de
aprendizado; carregar apenas `best.pt` inicia outro treino. O checkpoint só
existe depois da primeira época concluída.

## Depois que o treino terminar

Execute a célula seguinte após o treino novo **ou** o retomado terminar. Ela
copia para o Drive os gráficos, parâmetros e métricas que o callback não copia.
Os pesos já devem estar no Drive desde a primeira época; confira a pasta
`MyDrive/ALPR/rodosol-initial/weights`.

```python
from pathlib import Path
from shutil import copytree

run_dir = Path(model.trainer.save_dir)
copytree(run_dir, backup_dir.parent, dirs_exist_ok=True)
```

O texto abaixo descreve as etapas da pesquisa; não são células de código.

Compare o modelo original e o novo na mesma validação e no mesmo limiar de
detecção, com resultados separados por carro/moto e placa antiga/Mercosul.
Depois, avalie uma vez no teste oficial e nos vídeos externos. O OCR será
avaliado separadamente em recortes anotados e em recortes do detector.

Os termos da base limitam seu uso à pesquisa acadêmica não comercial. Cite o
artigo indicado em `citation.bib` e mantenha o ZIP e os pesos derivados em
armazenamento privado.
