import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import sympy as sp
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application,
    convert_xor
)
from matplotlib.lines import Line2D
from re import sub

def interpretar_funcao(texto):
    """Aceita formatos como '2x^2 + sen(y)' ou 'x**2 + sin(y)' sem dar erro."""
    texto_limpo = (
        texto.replace("sen", "sin")
             .replace("tg", "tan")
             .replace("ln", "log")
    )
    transformacoes = standard_transformations + (
        implicit_multiplication_application,
        convert_xor
    )
    return parse_expr(texto_limpo, transformations=transformacoes)

def avaliar_na_malha(expr, v1, v2, extras, X, Y):
    """Converte a expressão simbólica do SymPy para matriz numérica do NumPy."""
    expr_2d = expr.subs(extras)
    fn = sp.lambdify((v1, v2), expr_2d, modules=['numpy'])
    with np.errstate(all='ignore'):
        res = np.asarray(fn(X, Y), dtype=float)
        res = np.broadcast_to(res, X.shape).copy()
        res[~np.isfinite(res)] = np.nan
    return res

def executar_mini_geogebra(equacao, margem_x, margem_y):
    if not equacao:
        equacao = "sin(x)*cos(y)"
        print(f"Usando função padrão: {equacao}")

    if not margem_x:
        margem_x = 10
    if not margem_y:
        margem_y = 10

    # 1. Interpreta a função e detecta todas as variáveis automaticamente
    f_expr = interpretar_funcao(equacao)
    vars_list = sorted(list(f_expr.free_symbols), key=lambda s: str(s))

    for v_padrao in [sp.Symbol('x'), sp.Symbol('y')]:
        if len(vars_list) < 2 and v_padrao not in vars_list:
            vars_list.append(v_padrao)
    vars_list = sorted(vars_list, key=lambda s: str(s))

    # 2. Calcula todas as derivadas parciais e a integral múltipla
    derivadas = {v: sp.diff(f_expr, v) for v in vars_list}

    int_expr = f_expr
    for v in vars_list:
        int_expr = sp.integrate(int_expr, v)

    str_vars = ", ".join(map(str, vars_list))
    str_difs = " ".join([f"d{v}" for v in vars_list])

    info = f"""
Variáveis identificadas ({len(vars_list)}): {str_vars}\n
Função original : f({str_vars}) = {f_expr}\n
Integral múltipla: ∫...∫ f {str_difs} = {int_expr} + C\n
"""
    for v, d_expr in derivadas.items():
        info += f"Derivada parcial: ∂f/∂{v} = {d_expr}\n\n"

    # 3. Prepara a malha 3D (projeta nas 2 primeiras variáveis e fixa extras em 1)
    v1, v2 = vars_list[0], vars_list[1]
    extras = {v: 1 for v in vars_list[2:]}
    if extras:
        extras_fmt = ", ".join([f"{k}=1" for k in extras])
        print(f"Nota: Gráfico 3D projetado em ({v1}, {v2}) com {extras_fmt}.")

    X_axis = np.linspace(-abs(margem_x), abs(margem_x), 80)
    Y_axis = np.linspace(-abs(margem_y), abs(margem_y), 80)
    X, Y = np.meshgrid(X_axis, Y_axis)

    Z_f = avaliar_na_malha(f_expr, v1, v2, extras, X, Y)
    Z_int = avaliar_na_malha(int_expr, v1, v2, extras, X, Y)
    Z_dv1 = avaliar_na_malha(derivadas[v1], v1, v2, extras, X, Y)
    Z_dv2 = avaliar_na_malha(derivadas[v2], v1, v2, extras, X, Y)

    # 5. Gera a tela com os gráficos 3D separados
    fig = plt.figure(figsize=(16, 10))

    fig.suptitle(
        f"Análise 3D para f({str_vars}) = {f_expr}",
        fontsize=13,
        fontweight="bold"
    )

    # Gráfico 1: Superfície da Função Original
    ax1 = fig.add_subplot(2, 2, 1, projection='3d')

    ax1.plot_surface(
        X, Y, Z_f,
        cmap='viridis',
        alpha=0.85,
        edgecolor='none'
    )

    ax1.set_title("1. Superfície da Função Original")
    ax1.set_xlabel(str(v1))
    ax1.set_ylabel(str(v2))
    ax1.set_zlabel("f(x,y)")


    # Gráfico 2: Malha da Integral Múltipla
    ax2 = fig.add_subplot(2, 2, 2, projection='3d')

    ax2.plot_wireframe(
        X, Y, Z_int,
        color='black',
        alpha=0.75,
        rstride=3,
        cstride=3
    )

    ax2.set_title("2. Malha da Integral Múltipla")
    ax2.set_xlabel(str(v1))
    ax2.set_ylabel(str(v2))
    ax2.set_zlabel("Integral")


    # Gráfico 3: Derivada Parcial em relação a v1
    ax3 = fig.add_subplot(2, 2, 3, projection='3d')

    ax3.plot_surface(
        X, Y, Z_dv1,
        cmap='coolwarm',
        alpha=0.85,
        edgecolor='none'
    )

    ax3.set_title(f"3. Derivada Parcial ∂f/∂{v1}")
    ax3.set_xlabel(str(v1))
    ax3.set_ylabel(str(v2))
    ax3.set_zlabel("Derivada")


    # Gráfico 4: Derivada Parcial em relação a v2
    ax4 = fig.add_subplot(2, 2, 4, projection='3d')

    ax4.plot_surface(
        X, Y, Z_dv2,
        cmap='plasma',
        alpha=0.85,
        edgecolor='none'
    )

    ax4.set_title(f"4. Derivada Parcial ∂f/∂{v2}")
    ax4.set_xlabel(str(v1))
    ax4.set_ylabel(str(v2))
    ax4.set_zlabel("Derivada")


    plt.tight_layout()
    return plt, info

def determinar_plano_tangente(equacao, ponto):

    # 1. Interpreta a função
    f_expr = interpretar_funcao(equacao)

    vars_list = sorted(
        list(f_expr.free_symbols),
        key=lambda s: str(s)
    )

    for v_padrao in [sp.Symbol('x'), sp.Symbol('y')]:
        if len(vars_list) < 2 and v_padrao not in vars_list:
            vars_list.append(v_padrao)

    vars_list = sorted(vars_list, key=lambda s: str(s))

    if len(vars_list) != 2:
        raise ValueError("A função precisa ter exatamente duas variáveis.")

    v1, v2 = vars_list

    str_vars = ", ".join(map(str, vars_list))

    # 2. Interpreta as coordenadas do ponto
    if isinstance(ponto, str):
        coordenadas = ponto.strip().strip("()").split(",")
        coordenadas = [float(c.strip()) for c in coordenadas]
    else:
        coordenadas = [float(c) for c in ponto]

    if len(coordenadas) != 2:
        raise ValueError("Informe duas coordenadas: (x, y).")

    a, b = coordenadas

    coordenadas_ponto = {
        v1: a,
        v2: b
    }

    # 3. Calcula as derivadas parciais
    derivadas = {
        v: sp.diff(f_expr, v)
        for v in vars_list
    }

    df_v1 = derivadas[v1]
    df_v2 = derivadas[v2]

    # 4. Avalia a função e as derivadas no ponto
    z0 = f_expr.subs(coordenadas_ponto)

    fx0 = df_v1.subs(coordenadas_ponto)
    fy0 = df_v2.subs(coordenadas_ponto)

    # Verifica se os valores são finitos
    valores = [z0, fx0, fy0]

    if any(valor.is_finite is False for valor in valores):
        raise ValueError("A função ou suas derivadas não são finitas no ponto.")

    z0 = float(z0)
    fx0 = float(fx0)
    fy0 = float(fy0)

    # 5. Determina a equação do plano tangente
    plano = (
        z0
        + fx0 * (v1 - a)
        + fy0 * (v2 - b)
    )

    plano = sp.expand(plano)

    info = f"""
    Função original: f({str_vars}) = {f_expr}\n
    Ponto escolhido: ({a}, {b}, {z0})\n
    Derivada parcial ∂f/∂{v1}: {df_v1}\n
    Derivada parcial ∂f/∂{v2}: {df_v2}\n
    Plano tangente: z = {plano}
    """

    # 6. Cria a malha 3D
    # Define uma margem ao redor do ponto
    margem = 2.5

    # Calcula os limites dinamicamente
    x_min = min(-2.5, a - margem)
    x_max = max(2.5, a + margem)

    y_min = min(-2.5, b - margem)
    y_max = max(2.5, b + margem)

    if x_max > abs(x_min):
        x_min = -x_max
    else:
        if x_min < 0:
            x_max = -x_min
    if y_max > abs(y_min):
        y_min = -y_max
    else:
        if y_min < 0:
            y_max = -y_min

    # Cria os eixos
    x = np.linspace(x_min, x_max, 100)
    y = np.linspace(y_min, y_max, 100)

    X, Y = np.meshgrid(x, y)

    # Converte as expressões simbólicas para NumPy
    funcao_np = sp.lambdify(
        (v1, v2), f_expr, modules='numpy'
    )

    plano_np = sp.lambdify(
        (v1, v2), plano, modules='numpy'
    )

    # Calcula as superfícies
    Z_f = np.asarray(funcao_np(X, Y))
    Z_tan = np.asarray(plano_np(X, Y))

    # Garante que ambas sejam matrizes compatíveis com X e Y
    Z_f = np.broadcast_to(Z_f, X.shape)
    Z_tan = np.broadcast_to(Z_tan, X.shape)

    # 7. Desenha o gráfico
    fig = plt.figure(figsize=(11, 8))

    fig.suptitle(
        f"Plano tangente de f({str_vars}) = {f_expr}",
        fontsize=13,
        fontweight="bold"
    )

    ax = fig.add_subplot(1, 1, 1, projection='3d')

    # Superfície original
    ax.plot_surface(
        X, Y, Z_f,
        cmap='viridis',
        alpha=0.82,
        edgecolor='none'
    )

    # Plano tangente
    ax.plot_surface(
        X, Y, Z_tan,
        color='orange',
        alpha=0.55,
        edgecolor='none'
    )

    # Ponto de tangência
    ax.scatter(
        a, b, z0,
        color='red',
        s=80,
        edgecolor='black'
    )

    # 8. Legenda
    ax.legend(handles=[
        Patch(facecolor='mediumseagreen',
              label='Superfície original'),

        Patch(facecolor='orange',
              label='Plano tangente'),

        Line2D([0], [0],
               marker='o',
               color='red',
               linestyle='none',
               label='Ponto de tangência')
    ], loc='upper right', fontsize=8)

    ax.set_xlabel(str(v1))
    ax.set_ylabel(str(v2))
    ax.set_zlabel("Z")

    ax.set_title(f"Plano tangente no ponto ({a}, {b})")

    ax.view_init(elev=25, azim=-55)

    plt.tight_layout()

    return fig, info
