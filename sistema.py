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

class ErroDeDominio(ValueError):
    def __init__(self, mensagem, dominios):
        super().__init__(mensagem)
        self.dominios = dominios

def descrever_dominio_real(expr, variaveis):
    # shortcut: covers logs, rational powers and common trig restrictions; add rules for other restricted functions when needed.
    reais = {v: sp.Symbol(str(v), real=True) for v in variaveis}
    expr = expr.xreplace(reais)
    condicoes = []
    funcoes_conhecidas = {
        sp.log, sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc,
        sp.asin, sp.acos, sp.atan, sp.sinh, sp.cosh, sp.tanh,
        sp.coth, sp.sech, sp.csch, sp.asinh, sp.acosh, sp.atanh,
        sp.acoth, sp.asec, sp.acsc, sp.exp, sp.Abs, sp.sign,
        sp.floor, sp.ceiling,
    }
    funcoes_desconhecidas = set()

    for node in sp.preorder_traversal(expr):
        if node.func is sp.log:
            condicoes.append(sp.Gt(node.args[0], 0))
            if len(node.args) > 1:
                condicoes.extend((sp.Gt(node.args[1], 0), sp.Ne(node.args[1], 1)))
        elif node.func is sp.Pow and node.exp.is_Rational:
            p, q = node.exp.p, node.exp.q
            if q % 2 == 0:
                condicoes.append(sp.Gt(node.base, 0) if p < 0 else sp.Ge(node.base, 0))
            elif p < 0:
                condicoes.append(sp.Ne(node.base, 0))
        elif node.func in (sp.asin, sp.acos):
            condicoes.extend((sp.Ge(node.args[0], -1), sp.Le(node.args[0], 1)))
        elif node.func is sp.acosh:
            condicoes.append(sp.Ge(node.args[0], 1))
        elif node.func is sp.atanh:
            condicoes.extend((sp.Gt(node.args[0], -1), sp.Lt(node.args[0], 1)))
        elif node.func is sp.acoth:
            condicoes.append(sp.Or(sp.Lt(node.args[0], -1), sp.Gt(node.args[0], 1)))
        elif node.func in (sp.asec, sp.acsc):
            condicoes.append(sp.Or(sp.Le(node.args[0], -1), sp.Ge(node.args[0], 1)))
        elif node.func in (sp.tan, sp.sec):
            condicoes.append(sp.Ne(sp.cos(node.args[0]), 0))
        elif node.func in (sp.cot, sp.csc):
            condicoes.append(sp.Ne(sp.sin(node.args[0]), 0))
        elif node.func in (sp.coth, sp.csch):
            condicoes.append(sp.Ne(sp.sinh(node.args[0]), 0))

        if node.is_Function and node.func not in funcoes_conhecidas:
            funcoes_desconhecidas.add(node.func)

    condicoes = list(dict.fromkeys(sp.simplify(c) for c in condicoes))
    if sp.S.false in condicoes:
        return "A função não tem domínio real."
    condicoes = [c for c in condicoes if c is not sp.S.true]

    por_variavel = {reais[v]: [] for v in variaveis}
    conjuntas = []
    for condicao in condicoes:
        simbolos = condicao.free_symbols.intersection(por_variavel)
        if len(simbolos) == 1:
            por_variavel[next(iter(simbolos))].append(condicao)
        elif len(simbolos) > 1:
            conjuntas.append(condicao)

    simbolos_conjuntos = set().union(*(c.free_symbols for c in conjuntas)) if conjuntas else set()
    simbolos_desconhecidos = set().union(*(
        node.free_symbols
        for node in sp.preorder_traversal(expr)
        if node.is_Function and node.func in funcoes_desconhecidas
    )) if funcoes_desconhecidas else set()

    linhas = ["**Domínio real da função:**"]
    for variavel in variaveis:
        simbolo = reais[variavel]
        if por_variavel[simbolo]:
            try:
                restricao = sp.reduce_inequalities(por_variavel[simbolo], simbolo)
                linhas.append(f"- ${sp.latex(restricao)}$")
            except Exception:
                restricao = sp.And(*por_variavel[simbolo])
                linhas.append(f"- Restrição de `{variavel}`: ${sp.latex(restricao)}$")
        elif simbolo in simbolos_conjuntos:
            continue
        elif simbolo in simbolos_desconhecidos:
            linhas.append(f"- Domínio de `{variavel}` não determinado automaticamente")
        else:
            linhas.append(rf"- ${sp.latex(simbolo)} \in \mathbb{{R}}$")

    for condicao in conjuntas:
        descricao = condicao
        for simbolo in reversed(list(reais.values())):
            try:
                descricao = sp.solve_univariate_inequality(
                    condicao, simbolo, relational=True
                )
                break
            except Exception:
                pass
        linhas.append(f"- Condição conjunta: ${sp.latex(descricao)}$")

    if funcoes_desconhecidas:
        nomes = ", ".join(sorted(f.__name__ for f in funcoes_desconhecidas))
        linhas.append(f"Não foi possível determinar completamente o domínio de: {nomes}.")
    return "\n\n".join(linhas)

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
    latex_vars = ", ".join(sp.latex(v) for v in vars_list)
    diferenciais = r"\,".join(rf"\mathrm{{d}}{sp.latex(v)}" for v in vars_list)
    info = [
        f"**Variáveis identificadas ({len(vars_list)}):** {str_vars}",
        "**Função original:**",
        f"$$f({latex_vars}) = {sp.latex(f_expr)}$$",
        "**Integral múltipla:**",
        f"$$\\int\\cdots\\int f\\,{diferenciais} = {sp.latex(int_expr)} + C$$",
    ]
    for v, d_expr in derivadas.items():
        info.extend((
            f"**Derivada parcial em relação a {v}:**",
            rf"$$\frac{{\partial f}}{{\partial {sp.latex(v)}}} = {sp.latex(d_expr)}$$",
        ))
    info = "\n\n".join(info)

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
        rf"Análise 3D para $f({latex_vars}) = {sp.latex(f_expr)}$",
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

    ax3.set_title(rf"3. Derivada parcial $\frac{{\partial f}}{{\partial {sp.latex(v1)}}}$")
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

    ax4.set_title(rf"4. Derivada parcial $\frac{{\partial f}}{{\partial {sp.latex(v2)}}}$")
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
    else:
        coordenadas = ponto

    if len(coordenadas) != 2:
        raise ValueError("Informe duas coordenadas: (x, y).")

    try:
        a_exato, b_exato = [sp.Rational(str(c).strip()) for c in coordenadas]
        a, b = float(a_exato), float(b_exato)
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        raise ValueError("Informe duas coordenadas reais e finitas.") from None
    if not np.isfinite([a, b]).all():
        raise ValueError("Informe duas coordenadas reais e finitas.")

    coordenadas_ponto = {
        v1: a_exato,
        v2: b_exato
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

    # O plano tangente real só existe se a função e as derivadas forem reais e finitas.
    valores = [z0, fx0, fy0]

    try:
        z0_num, fx0_num, fy0_num = map(float, valores)
    except (TypeError, ValueError, OverflowError):
        valores_reais_e_finitos = False
    else:
        valores_reais_e_finitos = np.isfinite([z0_num, fx0_num, fy0_num]).all()

    if not valores_reais_e_finitos:
        raise ErroDeDominio(
            "A função ou suas derivadas não têm valores reais e finitos no ponto; "
            "não é possível calcular um plano tangente real.",
            descrever_dominio_real(f_expr, vars_list),
        )

    # 5. Determina a equação do plano tangente
    plano = (
        z0
        + fx0 * (v1 - a_exato)
        + fy0 * (v2 - b_exato)
    )

    reta_v1 = sp.expand(z0 + fx0 * (v1 - a_exato))
    reta_v2 = sp.expand(z0 + fy0 * (v2 - b_exato))
    plano = sp.expand(plano)

    latex_vars = ", ".join(sp.latex(v) for v in vars_list)
    info = "\n\n".join((
        "**Função original:**",
        f"$$f({latex_vars}) = {sp.latex(f_expr)}$$",
        "**Ponto escolhido:**",
        f"$$({sp.latex(a_exato)}, {sp.latex(b_exato)}, {sp.latex(z0)})$$",
        "**Derivadas parciais:**",
        rf"$$\frac{{\partial f}}{{\partial {sp.latex(v1)}}} = {sp.latex(df_v1)}$$",
        rf"$$\frac{{\partial f}}{{\partial {sp.latex(v2)}}} = {sp.latex(df_v2)}$$",
        f"**Reta tangente na direção de {v1}:**",
        rf"$${sp.latex(v2)} = {sp.latex(b_exato)},\quad z = {sp.latex(reta_v1)}$$",
        f"**Reta tangente na direção de {v2}:**",
        rf"$${sp.latex(v1)} = {sp.latex(a_exato)},\quad z = {sp.latex(reta_v2)}$$",
        "**Plano tangente:**",
        f"$$z = {sp.latex(plano)}$$",
    ))

    # 6. Cria a malha 3D
    # Define uma margem ao redor do ponto
    margem = 5

    x_min, x_max = a - margem, a + margem
    y_min, y_max = b - margem, b + margem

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

    def preparar_superficie(valores):
        valores = np.broadcast_to(np.asarray(valores), X.shape)
        if np.iscomplexobj(valores):
            valores = np.where(np.isclose(valores.imag, 0), valores.real, np.nan)
        valores = np.array(valores, dtype=float, copy=True)
        valores[~np.isfinite(valores)] = np.nan
        return valores

    # Valores fora do domínio real ficam como lacunas na superfície.
    with np.errstate(all='ignore'):
        Z_f = preparar_superficie(funcao_np(X, Y))
        Z_tan = preparar_superficie(plano_np(X, Y))

    if np.isnan(Z_f).any():
        info += "\n\n> Trechos da superfície sem valores reais e finitos foram omitidos do gráfico."

    # 7. Desenha o gráfico
    fig = plt.figure(figsize=(11, 8))

    fig.suptitle(
        rf"Plano tangente de $f({latex_vars}) = {sp.latex(f_expr)}$",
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
        a, b, z0_num,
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
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)

    ax.set_title(
        rf"Plano tangente no ponto $({sp.latex(a_exato)}, {sp.latex(b_exato)})$"
    )

    ax.view_init(elev=25, azim=-55)

    plt.tight_layout()

    return fig, info
