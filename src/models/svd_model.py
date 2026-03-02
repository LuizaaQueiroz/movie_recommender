import pandas as pd
from sklearn.decomposition import TruncatedSVD
import numpy as np
from scipy.sparse.linalg import svds

import pandas as pd
import numpy as np
from scipy.sparse.linalg import svds

def treinar_svd(matriz, n_components=50):

    medias_usuario = matriz.mean(axis=1)

    matriz_centralizada = matriz.sub(medias_usuario, axis=0)
    matriz_centralizada = matriz_centralizada.fillna(0)

    U, sigma, Vt = svds(matriz_centralizada.values, k=n_components)

    sigma = np.diag(sigma)

    matriz_reconstruida = np.dot(np.dot(U, sigma), Vt)

    matriz_reconstruida = pd.DataFrame(
        matriz_reconstruida,
        index=matriz.index,
        columns=matriz.columns
    )

    matriz_reconstruida = matriz_reconstruida.add(medias_usuario, axis=0)

    return matriz_reconstruida

def recomendar_svd(user_id, matriz_reconstruida, matriz_usuario_filme, movies, top_n=5):

    # Previsões do usuário
    user_predicoes = matriz_reconstruida.loc[user_id]

    # Ordenar maiores notas previstas
    recomendacoes = user_predicoes.sort_values(ascending=False)

    # Filmes realmente avaliados (na matriz original!)
    filmes_avaliados = matriz_usuario_filme.loc[user_id].dropna().index

    # Remover da lista de recomendação
    recomendacoes = recomendacoes.drop(filmes_avaliados, errors='ignore')

    top_filmes = recomendacoes.head(top_n).reset_index()
    top_filmes.columns = ["movieId", "score_previsto"]

    top_filmes = top_filmes.merge(movies, on="movieId")

    return top_filmes[["title", "score_previsto"]]