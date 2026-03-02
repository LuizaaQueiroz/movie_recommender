def criar_matriz_usuario_filme(ratings):
    matriz = ratings.pivot_table(
        index="userId",
        columns="movieId",
        values="rating"
    )
    return matriz