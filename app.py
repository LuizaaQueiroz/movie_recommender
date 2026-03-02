import streamlit as st
import pandas as pd

from src.data_loader import carregar_dados
from src.preprocessing import criar_matriz_usuario_filme
from src.similarity import calcular_similaridade_itens
from src.recommender import recomendar_filmes, baseline_popularidade
from src.models.svd_model import treinar_svd, recomendar_svd
from src.evaluation import avaliar_svd


st.set_page_config(page_title="Movie Recommender", layout="wide")


@st.cache_data
def carregar_base():
    return carregar_dados()


@st.cache_data
def preparar_matriz(ratings):
    return criar_matriz_usuario_filme(ratings)


@st.cache_resource
def preparar_svd(matriz):
    return treinar_svd(matriz, n_components=50)


@st.cache_resource
def preparar_similaridade(matriz):
    return calcular_similaridade_itens(matriz)


def main():
    st.title("Sistema de Recomendação de Filmes")
    st.markdown("Aplicação baseada em Filtragem Colaborativa e Fatoração de Matrizes (SVD).")

    ratings, movies = carregar_base()
    matriz = preparar_matriz(ratings)

    with st.sidebar:
        st.header("Configurações")
        modelo = st.selectbox(
            "Modelo de Recomendação",
            ["Popularidade", "Similaridade Item-Based", "SVD"]
        )

        if modelo == "Similaridade Item-Based":
            movie_id = st.number_input(
                "ID do Filme Base",
                min_value=int(movies["movieId"].min()),
                max_value=int(movies["movieId"].max()),
                value=1
            )
        else:
            movie_id = None

        if modelo == "SVD":
            user_id = st.number_input(
                "ID do Usuário",
                min_value=int(ratings["userId"].min()),
                max_value=int(ratings["userId"].max()),
                value=1
            )
        else:
            user_id = None

        gerar = st.button("Gerar Recomendações")

    col1, col2 = st.columns([3, 1])

    with col2:
        st.subheader("Métrica do Modelo")
        rmse = avaliar_svd(ratings, criar_matriz_usuario_filme, treinar_svd)
        st.metric(label="RMSE (SVD)", value=f"{rmse:.4f}")

    with col1:
        if gerar:
            if modelo == "Popularidade":
                recomendacoes = baseline_popularidade(ratings, movies).head(10)
                st.subheader("Top 10 Filmes Mais Bem Avaliados")
                st.dataframe(recomendacoes, use_container_width=True)

            elif modelo == "Similaridade Item-Based":
                similaridade_df = preparar_similaridade(matriz)
                recomendacoes = recomendar_filmes(movie_id, similaridade_df, movies)
                st.subheader("Filmes Recomendados")
                st.dataframe(recomendacoes, use_container_width=True)

            elif modelo == "SVD":
                matriz_reconstruida = preparar_svd(matriz)
                recomendacoes = recomendar_svd(
                    user_id,
                    matriz_reconstruida,
                    matriz,
                    movies
                )
                st.subheader("Filmes Recomendados")
                st.dataframe(recomendacoes, use_container_width=True)


if __name__ == "__main__":
    main()
