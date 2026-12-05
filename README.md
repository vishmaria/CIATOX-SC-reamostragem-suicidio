# Impacto da reamostragem na predição de óbito por suicídio

Projeto de Trabalho de Conclusão de Curso que avalia o impacto de diferentes métodos de reamostragem (Edited Nearest Neighbours, SMOTE e SMOTE-ENN) no desempenho de modelos de aprendizado de máquina para predizer óbito por suicídio com base nos dados de tentativas de suicídio por intoxicação registrados pelo CIATox/SC.

## Objetivo geral

Avaliar o impacto dos métodos Edited Nearest Neighbours (ENN), SMOTE e SMOTE-ENN no desempenho de modelos de aprendizado de máquina para predizer óbito por suicídio com base nos dados do CIATox/SC.

## Objetivos específicos

- Explorar e caracterizar os dados utilizados no estudo.
- Preparar os dados para a construção dos modelos preditivos.
- Comparar os resultados dos modelos sem reamostragem e com ENN, SMOTE e SMOTE-ENN.
- Analisar como cada método influencia o desempenho na identificação dos casos de óbito por suicídio.

## Conteúdo do repositório

```text
CIATOX-SC-reamostragem-suicidio/
├── README.md                          
├── .gitignore                         
├── eda.ipynb                           # Análise exploratória dos dados
├── modelagem.ipynb                     # Preparação, reamostragem, treinamento e avaliação
├── pyproject.toml                      # Metadados e configuração do pacote personalizado
├── requirements.txt                    # Dependências Python do projeto
├── assets/                              # Recursos visuais               
├── src/
│   ├── custom/                          # Componentes personalizados para aplicar ENN e SMOTE-ENN no CatBoost
│          └── resampler_catboost/
│              ├── __init__.py              # Inicialização do módulo de resampling
│              └── resampler_catboost.py    # Resamplers personalizados para pipelines com CatBoost
│   
├── models/                              # Modelos treinados serializados em arquivos .pkl
├── results/                             # Resultados de validação cruzada (30 experimentos independentes) em arquivos .parquet
└── catboost_info/                       # Registros e métricas dos treinamentos do CatBoost
    └── fold-0/ ... fold-4/              # Logs de cada partição da validação cruzada
        └── métricas e eventos           # Resultados de treinamento e avaliação por partição
```