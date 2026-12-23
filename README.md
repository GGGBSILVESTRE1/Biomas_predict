# Previsão de biomassa de pastagem

Estima a biomassa verde seca de uma pastagem (`GDM_g`, em gramas) a partir de uma
foto e de medidas simples de campo: altura do pasto e NDVI.

A pergunta do projeto é: **a foto melhora a previsão além do que altura, NDVI e
espécie já explicam?** Por isso a rede neural é comparada com modelos que usam
apenas a tabela.

## Dados

Fotos da competição [CSIRO Image2Biomass](https://arxiv.org/abs/2510.22916), do
Kaggle. O treino público tem 357 fotos de pastagens de quatro estados da Austrália.

O teste da competição traz só a foto, sem altura, NDVI, espécie, estado e data.
Este projeto trata outro cenário, em que essas medidas foram feitas no campo, e
**não gera submissão para a competição**.

## Resultados

_Pendentes: serão preenchidos com a execução nos dados reais._

## Como a avaliação funciona

- **Validação:** 5 folds com `GroupKFold`, agrupando por data + estado. Fotos da
  mesma coleta são parecidas; com divisão aleatória elas cairiam no treino e no
  teste, e o erro pareceria menor do que é em uma coleta nova.
- **Sem vazamento:** a escala e o one-hot são ajustados só no treino de cada fold.
- **Escolha da época:** a CNN separa cerca de 15% dos grupos de treino para escolher
  a melhor época. O fold de teste só é usado para medir o erro final.
- **Mesma régua:** todos os modelos usam os mesmos folds e atributos tabulares.

| Modelo | Entrada | Papel |
|---|---|---|
| Média | nenhuma | Piso: todo modelo útil precisa superá-la |
| Ridge | tabela | Relação linear |
| LightGBM | tabela | Relações não lineares |
| CNN híbrida | tabela + foto | ResNet18 pré-treinada + rede densa |

## Como executar

Requer [uv](https://docs.astral.sh/uv/) e os dados da competição em `data/raw/`
(`train.csv` e a pasta `train/`). Para usar dados em outra pasta, defina a variável
`BIOMAS_RAW_DIR`.

```bash
uv sync
uv run pytest
uv run python -m biomas_predict.baseline
uv run python -m biomas_predict.train
uv run python -m biomas_predict.evaluate   # refaz a tabela comparativa
```

No Windows, `uv sync` instala o PyTorch para CPU. Para treinar em uma GPU NVIDIA:

```bash
uv pip install --torch-backend=auto --reinstall-package torch --reinstall-package torchvision torch torchvision
uv run --no-sync python -m biomas_predict.train
```

## Estrutura

```
src/biomas_predict/
  config.py      caminhos, colunas e hiperparâmetros
  data.py        leitura, estação do ano e folds
  features.py    escala e one-hot
  dataset.py     Dataset e transformações de imagem
  models.py      arquitetura da CNN híbrida
  train.py       treino da CNN
  baseline.py    média, Ridge e LightGBM
  evaluate.py    métricas e tabela comparativa
notebooks/       01_eda (exploração) e 02_treino (análise dos resultados)
tests/           testes com dados sintéticos
data/ e models/  dados, previsões e pesos (fora do Git)
```

## Limitações

- São poucas fotos: a variação entre folds importa tanto quanto a média.
- Os hiperparâmetros são fixos, sem busca, em todos os modelos.
- A CNN treina com menos fotos que as baselines, porque reserva parte do treino para
  escolher a época.
