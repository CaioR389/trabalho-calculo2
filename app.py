import streamlit as st
import sistema

def main():
    st.title("CÁLCULO MULTIVARIÁVEL & DIRICHLET")

    try:
        margem_x, margem_y = st.text_input("Digite as margens, separadas por vírgula").split(",")
    except ValueError:
        st.write("Margens não válidas.")

    equacao = st.text_input("Digite a equação")

    if st.button("Exibir gráficos"):
        st.pyplot(sistema.executar_mini_geogebra(equacao.strip(), int(margem_x), int(margem_y)))

    equacao_plano = st.text_input("Digite a equação para avaliar o plano tangente")
    ponto = st.text_input("Digite um ponto (ex: \"(1,1)\")")

    if st.button("Exibir plano tangente"):
        st.pyplot(sistema.determinar_plano_tangente(equacao_plano.strip(), ponto))

if __name__ == "__main__":
    main()