import numpy as np
from sklearn.model_selection import train_test_split

def avaliar_svd(ratings, criar_matriz_usuario_filme, treinar_svd):

    # Separar treino e teste
    train, test = train_test_split(ratings, test_size=0.2, random_state=42)

    # Criar matriz só com treino
    matriz_treino = criar_matriz_usuario_filme(train)

    # Treinar SVD
    matriz_reconstruida = treinar_svd(matriz_treino, n_components=50)

    erros = []

    for _, row in test.iterrows():
        user = row["userId"]
        movie = row["movieId"]
        nota_real = row["rating"]

        # Só avaliar se o user e filme existem na matriz
        if user in matriz_reconstruida.index and movie in matriz_reconstruida.columns:
            nota_prevista = matriz_reconstruida.loc[user, movie]
            erros.append((nota_real - nota_prevista) ** 2)

    rmse = np.sqrt(np.mean(erros))

    return rmse