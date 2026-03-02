from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd

def calcular_similaridade_itens(matriz_usuario_filme):
    matriz_preenchida = matriz_usuario_filme.fillna(0)
    matriz_transposta = matriz_preenchida.T

    similaridade = cosine_similarity(matriz_transposta)

    similaridade_df = pd.DataFrame(
        similaridade,
        index=matriz_transposta.index,
        columns=matriz_transposta.index
    )

    return similaridade_df