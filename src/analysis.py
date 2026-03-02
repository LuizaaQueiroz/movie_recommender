def explorar_dados(ratings):
    print("\nPrimeiras linhas do dataset:")
    print(ratings.head())

    print("\nInformações gerais:")
    print(ratings.info())

    print("\nEstatísticas descritivas:")
    print(ratings.describe())