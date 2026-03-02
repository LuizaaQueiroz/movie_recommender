# Sistema de Recomendação de Filmes

## 1. Introdução

Este projeto consiste no desenvolvimento de um Sistema de Recomendação
de Filmes utilizando técnicas de Filtragem Colaborativa e Fatoração de
Matrizes (SVD - Singular Value Decomposition).

O principal objetivo é analisar e comparar diferentes abordagens de
recomendação, avaliando seu desempenho preditivo por meio de métricas
quantitativas.

O desenvolvimento foi conduzido com foco em:

-   Arquitetura modular
-   Separação clara de responsabilidades
-   Avaliação formal de modelos
-   Reprodutibilidade experimental
-   Organização estruturada do código-fonte

------------------------------------------------------------------------

## 2. Base de Dados

O projeto utiliza o dataset MovieLens, amplamente empregado em pesquisas
acadêmicas na área de Sistemas de Recomendação.

O conjunto de dados contém:

-   Identificadores de usuários
-   Identificadores de filmes
-   Avaliações explícitas (ratings)
-   Metadados dos filmes (título e gêneros)

Os dados foram organizados no formato usuário-item, possibilitando a
aplicação de técnicas de filtragem colaborativa.

------------------------------------------------------------------------

## 3. Metodologias Implementadas

### 3.1 Baseline por Popularidade

Modelo simples que recomenda os filmes com maior média global de
avaliações.

Características:

-   Abordagem não personalizada
-   Baixa complexidade computacional
-   Utilizado como referência comparativa

------------------------------------------------------------------------

### 3.2 Filtragem Colaborativa Baseada em Itens

Calcula a similaridade entre filmes a partir das avaliações dos
usuários, utilizando similaridade cosseno, e recomenda itens
semelhantes.

Características:

-   Modelo personalizado
-   Baseado em vizinhança
-   Explora relações entre itens

------------------------------------------------------------------------

### 3.3 Fatoração de Matrizes com SVD

Implementação da técnica de Decomposição em Valores Singulares (SVD)
para aprendizado de representações latentes de usuários e itens.

Etapas do processo:

1.  Construção da matriz usuário-filme
2.  Centralização das avaliações pela média do usuário
3.  Aplicação de `scipy.sparse.linalg.svds`
4.  Reconstrução da matriz aproximada
5.  Readição da média do usuário

Essa abordagem permite capturar padrões latentes de preferência que não
são explicitamente observáveis por métodos baseados apenas em
similaridade.

------------------------------------------------------------------------

## 4. Avaliação Experimental

O modelo baseado em SVD foi avaliado por meio da métrica:

**RMSE (Root Mean Squared Error)**

Procedimento adotado:

-   Divisão dos dados em treino (80%) e teste (20%)
-   Treinamento exclusivamente com o conjunto de treino
-   Geração de previsões para o conjunto de teste
-   Cálculo do erro quadrático médio

Resultado obtido:

RMSE = 0.9304

Considerando a escala de avaliações do dataset (0.5 a 5.0), o resultado
indica desempenho preditivo satisfatório.

------------------------------------------------------------------------

## 5. Interface da Aplicação

O projeto inclui uma interface interativa desenvolvida com Streamlit
(arquivo `app.py`), permitindo:

-   Seleção do modelo de recomendação
-   Definição de usuário ou filme base
-   Visualização das recomendações em formato tabular
-   Exibição da métrica RMSE do modelo SVD

------------------------------------------------------------------------

## 6. Estrutura do Projeto

movie-recommender/ │ ├── src/ │ ├── data_loader.py │ ├──
preprocessing.py │ ├── similarity.py │ ├── recommender.py │ ├──
evaluation.py │ └── models/ │ └── svd_model.py │ ├── app.py ├── main.py
├── requirements.txt └── README.md

A organização do projeto separa claramente as camadas de:

-   Carregamento de dados
-   Pré-processamento
-   Modelagem
-   Avaliação
-   Execução

------------------------------------------------------------------------

## 7. Execução do Projeto

1.  Criar ambiente virtual:

    python -m venv venv

2.  Ativar o ambiente virtual

3.  Instalar dependências:

    pip install -r requirements.txt

4.  Executar versão de desenvolvimento:

    python main.py

5.  Executar interface web:

    streamlit run app.py

------------------------------------------------------------------------

## 8. Tecnologias Utilizadas

-   Python
-   Pandas
-   NumPy
-   SciPy
-   Scikit-learn
-   Streamlit

------------------------------------------------------------------------

## 9. Possíveis Extensões

-   Implementação de validação cruzada
-   Ajuste de hiperparâmetros
-   Inclusão de métricas adicionais (MAE, Precision@K)
-   Implantação em ambiente de nuvem
-   Desenvolvimento de API REST

------------------------------------------------------------------------

## Autora

Luiza Vitória Queiroz\
Bacharelado em Ciência da Computação
