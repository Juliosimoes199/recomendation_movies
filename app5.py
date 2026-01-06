import streamlit as st
import time
import pandas as pd
import joblib

# 1. Carregue o CSV de treino e o Xtrain já pivotado (o que você salvou antes)
df = pd.read_csv("train.csv")
# Use o arquivo que já está na estrutura correta para o modelo
Xtrain = pd.read_csv("Xtrain.csv", index_col=0) 

# Carregue o modelo
model = joblib.load("model_knn.joblib")

# Dicionário de capas (removendo duplicatas do df para o mapa ser limpo)
mapa_capas = df.drop_duplicates('titulo_original').set_index('titulo_original')['url_capa'].to_dict()

filmes = Xtrain.index.tolist()

st.title("🎬 Sistema de Recomendação de Filmes")

termo_pesquisa = st.text_input("Busque por um título...")

with st.expander("Resultados da pesquisa"):
    filmes_filtrados = [f for f in filmes if termo_pesquisa.lower() in f.lower()]

    if filmes_filtrados:
        for filme in filmes_filtrados[:20]:
            if st.button(filme, key=f"btn_{filme}"):
                
                # Interface do Filme Selecionado
                st.write("---")
                st.header(f"Você selecionou: {filme}")
                
                capa_selecionado = mapa_capas.get(filme, "")
                if isinstance(capa_selecionado, str) and capa_selecionado.startswith("http"):
                    st.image(capa_selecionado, width=300)

                
                # Pegamos o vetor do filme diretamente do Xtrain carregado
                vetor_filme = Xtrain.loc[[filme]].values.reshape(1, -1)
                
                # Buscamos os vizinhos
                distances, indices = model.kneighbors(vetor_filme, n_neighbors=4)
                
                # Traduzimos os índices para nomes de filmes (pulando o primeiro que é o próprio filme)
                recomendacoes = Xtrain.index[indices[0][1:]].tolist()

                st.write("---")
                st.subheader("Filmes recomendados para você:")
                
                # Exibição em Colunas (MUITO mais estável que o carrossel)
                cols = st.columns(3)
                for idx, sugestao in enumerate(recomendacoes[:6]):
                    with cols[idx % 3]:
                        capa = mapa_capas.get(sugestao, "https://via.placeholder.com/150x225?text=Sem+Capa")
                        st.image(capa, use_container_width=True)
                        st.caption(sugestao)
                
                # Se você REALMENTE quiser o carrossel, use um container estático que atualiza
                # mas note que isso dificultará clicar em novos filmes.
    else:
        st.write("Nenhum filme encontrado.")