import streamlit as st
import sistema

def main():
    st.title("Cálculo multivariável e visualização do plano tangente")

    try:
        margem_x, margem_y = st.text_input("Digite as margens, separadas por vírgula").split(",")
    except ValueError:
        st.write("Margens não válidas.")

    equacao = st.text_input("Digite a equação")

    if st.button("Exibir gráficos"):
        plt, info = sistema.executar_mini_geogebra(equacao.strip(), int(margem_x), int(margem_y))
        st.markdown(info)
        st.pyplot(plt)

    equacao_plano = st.text_input("Digite a equação para avaliar o plano tangente")
    ponto = st.text_input("Digite um ponto (ex: \"(1,1)\")")

    if st.button("Exibir plano tangente"):
        try:
            plt, info = sistema.determinar_plano_tangente(equacao_plano.strip(), ponto)
        except ValueError as erro:
            st.error(str(erro))
            if isinstance(erro, sistema.ErroDeDominio):
                st.info(erro.dominios)
        else:
            st.markdown(info)
            st.pyplot(plt)

if __name__ == "__main__":
    main()
