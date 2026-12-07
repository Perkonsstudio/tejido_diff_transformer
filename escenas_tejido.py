"""Animaciones del proyecto: atención diferencial en diagramas de tejido.

Para renderizar (calidad media, rápido):
    manim -qm escenas_tejido.py Zigzag
    manim -qm escenas_tejido.py RestaAtencion
    manim -qm escenas_tejido.py FairIsleDistancia
    manim -qm escenas_tejido.py ElModeloTeje
Para la versión final usa -qh (1080p). Los videos salen en media/videos/escenas_tejido/.
"""
from manim import *
import numpy as np

# colores de la presentación (tema oscuro tipo SIAV)
FONDO = "#0B0D12"
PANEL = "#161B26"
LINEA = "#2A3242"
CLARO = "#E6E9EF"
SUAVE = "#A9B1C2"
CIAN = "#22D3EE"      # Diff Transformer y celdas de revés
MAGENTA = "#F0459B"   # Transformer normal y punto a predecir
AMBAR = "#FBBF24"     # la celda que tiene la respuesta
LIMA = "#A3E635"
FUENTE = "Space Grotesk"   # si no la tienes instalada, Manim usa otra parecida

config.background_color = FONDO

# un patrón real del libro (400S-018), fila 1 abajo
PATRON = ["KKPKPKPKPKPKPKK", "KKPKPKPKPKPKPKK", "KPKKKPKKKPKKKPK", "KPKKKPKKKPKKKPK",
          "KKPKPKPKPKPKPKK", "KKPKPKPKPKPKPKK", "KKKPKKKPKKKPKKK", "KKKPKKKPKKKPKKK"]

# una cenefa Fair Isle real (venados, Colour Knitting p. 37), fila 1 abajo; se repite cada 16 puntos
VENADOS = ['...##..##..##......##..##..##......#', '....##..##..##......##..##..##......',
           '.....##..##..##......##..##..##.....', '......##..##..##......##..##..##....',
           '.....##..##..##......##..##..##.....', '..#############...#############...##',
           '.##.###########..##.###########..##.', '##..###########.##..###########.##..',
           '....############....############....', '..#####...###..#..#####...###..#..##',
           '..##.##.#.........##.##.#.........##', '...#####..#........#####..#........#',
           '.....#.##...#........#.##...#.......', '....##.##.....#.....##.##.....#.....',
           '#...#...##......#...#...##......#...', '..#.#....#........#.#....#........#.']


def txt(s, size=28, color=CLARO, **kw):
    return Text(s, font=FUENTE, font_size=size, color=color, **kw)


def cuadricula(filas, lado=0.42, lleno="P"):
    """Cuadrícula de cuadritos; las celdas 'llenas' van oscuras. Devuelve (grupo, dict (fila, col) -> cuadro)."""
    alto, ancho = len(filas), len(filas[0])
    celdas = {}
    grupo = VGroup()
    for r, fila in enumerate(filas):
        for c, s in enumerate(fila):
            sq = Square(side_length=lado, stroke_width=1, stroke_color=FONDO)
            sq.set_fill(CIAN if s in (lleno, "#") else PANEL, opacity=1)
            sq.move_to(np.array([c * lado, r * lado, 0]))
            celdas[(r, c)] = sq
            grupo.add(sq)
    grupo.move_to(ORIGIN)
    return grupo, celdas


class Zigzag(Scene):
    """El diagrama se lee en el orden en que se teje y se vuelve una secuencia."""

    def construct(self):
        titulo = txt("Un diagrama de tejido se lee como un texto", 36).to_edge(UP, buff=0.4)
        filas = PATRON[:4]
        grid, celdas = cuadricula(filas, lado=0.5)
        grid.shift(UP * 0.6)
        nums = VGroup(*[txt(str(r + 1), 20, SUAVE).next_to(celdas[(r, 0)], LEFT, buff=0.2)
                        for r in range(len(filas))])
        self.play(Write(titulo), FadeIn(grid, lag_ratio=0.01), FadeIn(nums), run_time=1.5)

        # orden de tejido: fila 1 de derecha a izquierda, fila 2 de izquierda a derecha...
        orden = []
        for r in range(len(filas)):
            cols = range(len(filas[0]) - 1, -1, -1) if r % 2 == 0 else range(len(filas[0]))
            orden += [(r, c) for c in cols] + [(r, None)]

        marco = Square(side_length=0.5, stroke_color=MAGENTA, stroke_width=6).move_to(celdas[orden[0]])
        self.play(Create(marco), run_time=0.4)

        tokens = VGroup()
        x0 = -6.6
        y_tok = -2.6
        paso = 0.27
        for i, (r, c) in enumerate(orden[:3 * (len(filas[0]) + 1)]):
            if c is None:
                t = txt("|", 22, MAGENTA)
            else:
                t = txt(filas[r][c], 22, CIAN if filas[r][c] == "P" else SUAVE)
                self.play(marco.animate.move_to(celdas[(r, c)]), run_time=0.07)
            t.move_to(np.array([x0 + i * paso, y_tok, 0]))
            tokens.add(t)
            self.add(t)
        flecha = txt("…", 22, SUAVE).next_to(tokens, RIGHT, buff=0.15)
        self.add(flecha)
        nota = txt("K = derecho, P = revés, | = fin de fila", 22, SUAVE).next_to(tokens, DOWN, buff=0.35).align_to(tokens, LEFT)
        self.play(FadeIn(nota), FadeOut(marco))

        # la respuesta está filas atrás, a distancia variable
        r, c = 2, 5
        objetivo = Square(side_length=0.5, stroke_color=MAGENTA, stroke_width=7).move_to(celdas[(r, c)])
        pista = Square(side_length=0.5, stroke_color=AMBAR, stroke_width=7).move_to(celdas[(0, c)])
        curva = CurvedArrow(celdas[(r, c)].get_right(), celdas[(0, c)].get_right(), angle=-TAU / 4, color=AMBAR)
        texto = txt("para adivinar este punto hay que mirar filas atrás", 24, AMBAR).next_to(grid, DOWN, buff=0.35)
        self.play(Create(objetivo), Create(pista), Create(curva), FadeIn(texto), run_time=1.2)
        self.wait(2)


class RestaAtencion(Scene):
    """La idea del artículo: restar dos mapas de atención cancela el ruido común."""

    def construct(self):
        titulo = txt("Atención diferencial: restar para cancelar el ruido", 36).to_edge(UP, buff=0.4)
        self.play(Write(titulo))

        rng = np.random.default_rng(3)
        n = 8
        ruido = rng.uniform(0.15, 0.55, size=(n, n))
        senal = np.zeros((n, n)); senal[2, 5] = 0.6; senal[5, 5] = 0.35
        a1 = np.clip(ruido + senal, 0, 1)
        a2 = np.clip(ruido + rng.normal(0, 0.03, size=(n, n)), 0, 1)
        lam = 0.8
        dif = np.clip(a1 - lam * a2, 0, None)
        dif = dif / dif.max()

        def mapa(m, color):
            g = VGroup()
            for i in range(n):
                for j in range(n):
                    sq = Square(side_length=0.32, stroke_width=0.5, stroke_color=LINEA)
                    sq.set_fill(color, opacity=float(m[i, j]))
                    sq.move_to(np.array([j * 0.32, -i * 0.32, 0]))
                    g.add(sq)
            return g

        m1, m2, m3 = mapa(a1, MAGENTA), mapa(a2, MAGENTA), mapa(dif, CIAN)
        fila = VGroup(m1, m2, m3).arrange(RIGHT, buff=1.4).shift(DOWN * 0.3)
        menos = txt("− λ ×", 30).move_to((m1.get_right() + m2.get_left()) / 2)
        igual = txt("=", 40).move_to((m2.get_right() + m3.get_left()) / 2)
        e1 = txt("softmax(Q₁K₁ᵀ)", 24, SUAVE).next_to(m1, DOWN, buff=0.3)
        e2 = txt("softmax(Q₂K₂ᵀ)", 24, SUAVE).next_to(m2, DOWN, buff=0.3)
        e3 = txt("atención diferencial", 24, CIAN).next_to(m3, DOWN, buff=0.3)

        self.play(FadeIn(m1, lag_ratio=0.01), FadeIn(e1), run_time=1.2)
        self.play(FadeIn(menos), FadeIn(m2, lag_ratio=0.01), FadeIn(e2), run_time=1.2)
        nota = txt("los dos mapas comparten el ruido (lo que no importa)", 24, SUAVE).to_edge(DOWN, buff=0.5)
        self.play(FadeIn(nota))
        self.wait(0.8)
        self.play(FadeIn(igual), TransformFromCopy(VGroup(m1, m2), m3), FadeIn(e3), run_time=1.8)
        nota2 = txt("al restar, el ruido se cancela y queda lo relevante", 24, CIAN).to_edge(DOWN, buff=0.5)
        self.play(Transform(nota, nota2))
        foco = SurroundingRectangle(m3[2 * n + 5], color=AMBAR, buff=0.02, stroke_width=5)
        self.play(Create(foco))
        self.wait(2)


class FairIsleDistancia(Scene):
    """En una cenefa, cada celda es igual a la que está p puntos antes. ¿Quién la encuentra?"""

    def construct(self):
        titulo = txt("Fair Isle: la respuesta está a p = 16 puntos", 36).to_edge(UP, buff=0.35)
        grid, celdas = cuadricula(VENADOS, lado=0.19, lleno="#")
        grid.shift(UP * 1.15)
        self.play(Write(titulo), FadeIn(grid, lag_ratio=0.002), run_time=2)

        r, c, p = 10, 26, 16
        objetivo = Square(side_length=0.19, stroke_color=MAGENTA, stroke_width=6).move_to(celdas[(r, c)])
        pareja = Square(side_length=0.19, stroke_color=AMBAR, stroke_width=6).move_to(celdas[(r, c - p)])
        arco = ArcBetweenPoints(celdas[(r, c)].get_top(), celdas[(r, c - p)].get_top(), angle=PI / 2.2, color=AMBAR, stroke_width=4)
        arco.add_tip(tip_length=0.18)
        etiqueta = txt("16 puntos atrás", 22, AMBAR).next_to(grid, LEFT, buff=0.3).align_to(celdas[(r, 0)], DOWN)
        self.play(Create(objetivo))
        self.play(Create(arco), Create(pareja), FadeIn(etiqueta), run_time=1.2)
        self.wait(0.5)

        # barras de atención a la celda pareja (repeticiones de 9 a 16 puntos)
        base = DOWN * 2.9
        alto_max = 1.75

        def barra(v, color, x, nombre):
            b = Rectangle(width=1.3, height=max(v / 0.35 * alto_max, 0.04), stroke_width=0)
            b.set_fill(color, opacity=1).move_to(base + RIGHT * x, aligned_edge=DOWN)
            n = txt(nombre, 22, SUAVE).next_to(b, DOWN, buff=0.15)
            val = txt(f"{v:.3f}", 24, color).next_to(b, UP, buff=0.1)
            return b, n, val

        b1, n1, v1 = barra(0.019, MAGENTA, -1.2, "Transformer")
        b2, n2, v2 = barra(0.312, CIAN, 1.2, "Diff Transformer")
        sub = txt("atención a la celda pareja", 24, SUAVE).move_to(base + DOWN * 0.75)
        for b in (b1, b2):
            b.stretch_to_fit_height(0.01, about_edge=DOWN)
        self.play(FadeIn(n1), FadeIn(n2), FadeIn(sub), FadeIn(b1), FadeIn(b2))
        self.play(b1.animate.stretch_to_fit_height(max(0.019 / 0.35 * alto_max, 0.04), about_edge=DOWN),
                  b2.animate.stretch_to_fit_height(0.312 / 0.35 * alto_max, about_edge=DOWN), run_time=1.5)
        self.play(FadeIn(v1), FadeIn(v2))
        final = VGroup(txt("≈ 20 veces más", 28, CIAN), txt("atención en la", 26, CIAN), txt("celda correcta", 26, CIAN)).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        final.next_to(b2, RIGHT, buff=0.7).align_to(b2, UP)
        self.play(Write(final))
        self.wait(2)


class ElModeloTeje(Scene):
    """Le doy dos filas al modelo y él completa el resto, fila por fila."""

    def construct(self):
        titulo = txt("El modelo teje el resto del patrón", 36).to_edge(UP, buff=0.4)
        grid, celdas = cuadricula(PATRON, lado=0.55)
        for sq in grid:
            sq.set_opacity(0)
        self.add(grid)
        self.play(Write(titulo))
        dadas = 2
        for r in range(dadas):
            self.play(*[celdas[(r, c)].animate.set_opacity(1) for c in range(len(PATRON[0]))], run_time=0.4)
        linea = Line(celdas[(dadas - 1, 0)].get_corner(UL) + LEFT * 0.1, celdas[(dadas - 1, len(PATRON[0]) - 1)].get_corner(UR) + RIGHT * 0.1,
                     color=MAGENTA, stroke_width=4)
        dado = txt("filas dadas", 22, MAGENTA).next_to(linea, RIGHT, buff=0.2).shift(DOWN * 0.35)
        self.play(Create(linea), FadeIn(dado))
        for r in range(dadas, len(PATRON)):
            cols = range(len(PATRON[0]) - 1, -1, -1) if r % 2 == 0 else range(len(PATRON[0]))
            self.play(LaggedStart(*[celdas[(r, c)].animate.set_opacity(1) for c in cols], lag_ratio=0.06), run_time=0.9)
        nota = txt("generado punto por punto, en orden de tejido", 24, SUAVE).to_edge(DOWN, buff=0.5)
        self.play(FadeIn(nota))
        self.wait(2)
