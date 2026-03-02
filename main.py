from src.data_loader import carregar_dados
from src.preprocessing import criar_matriz_usuario_filme
from src.similarity import calcular_similaridade_itens
from src.recommender import recomendar_filmes, baseline_popularidade
from src.analysis import explorar_dados
from src.models.svd_model import treinar_svd, recomendar_svd
from src.evaluation import avaliar_svd

def main():

    ratings, movies = carregar_dados()

    explorar_dados(ratings)

    top_populares = baseline_popularidade(ratings, movies)
    print("\nTop 10 filmes populares:")
    print(top_populares.head(10))

    matriz = criar_matriz_usuario_filme(ratings)

    similaridade_df = calcular_similaridade_itens(matriz)

    movie_id = 1
    recomendacoes = recomendar_filmes(movie_id, similaridade_df, movies)

    print("\nRecomendações baseadas em similaridade:")
    print(recomendacoes)

    matriz_reconstruida = treinar_svd(matriz, n_components=50)

    user_id = 1
    recomendacoes_svd = recomendar_svd(
        user_id,
        matriz_reconstruida,
        matriz,
        movies
    )

    print("\nRecomendações via SVD:")
    print(recomendacoes_svd)
    rmse = avaliar_svd(ratings, criar_matriz_usuario_filme, treinar_svd)

    print(f"\nRMSE do modelo SVD: {rmse:.4f}")

if __name__ == "__main__":
    main()