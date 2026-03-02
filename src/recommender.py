import pandas as pd

def baseline_popularidade(ratings, movies, min_avaliacoes=50):

    media_filmes = ratings.groupby("movieId")["rating"].mean()
    contagem = ratings.groupby("movieId")["rating"].count()

    estatisticas = pd.DataFrame({
        "media": media_filmes,
        "quantidade": contagem
    })

    filmes_filtrados = estatisticas[estatisticas["quantidade"] >= min_avaliacoes]

    recomendacoes = (
        filmes_filtrados
        .sort_values("media", ascending=False)
        .reset_index()
        .merge(movies, on="movieId")
    )

    return recomendacoes[["title", "media", "quantidade"]]
def recomendar_filmes(movie_id, similaridade_df, movies, top_n=5):

    similaridades = similaridade_df[movie_id]
    similares_ordenados = similaridades.sort_values(ascending=False)
    similares_ordenados = similares_ordenados.drop(movie_id)

    top_filmes = similares_ordenados.head(top_n)

    recomendacoes = top_filmes.reset_index()
    recomendacoes.columns = ["movieId", "similaridade"]

    recomendacoes = recomendacoes.merge(movies, on="movieId")

    return recomendacoes[["title", "similaridade"]]