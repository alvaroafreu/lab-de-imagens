"""
Lab de Imagens: front-end (NiceGUI)

Este arquivo cuida SÓ da interface: telas, menus, parâmetros, gráficos e animações.
Todo o cálculo de processamento de imagens fica na pasta `backend/`; a única função que
este arquivo usa de lá é `processar` (veja backend/__init__.py).

Como rodar:
    pip install -r requirements.txt
    python app.py
"""
from __future__ import annotations

import base64
import io
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter
from nicegui import run, ui

from backend import processar

NOME_PROJETO = "Lab de Imagens"
SUBTITULO_PADRAO = (
    "Carregue uma foto, escolha uma transformação e compare o antes e o depois. "
    "Cada processo vem com uma explicação simples do que ele faz."
)

# ----------------------------------------------------------------------------
# Imagens de exemplo (geradas por código, nada para baixar)
# ----------------------------------------------------------------------------


def _padrao() -> Image.Image:
    """Cinza, com formas, barras e linhas: ótima para bordas, limiar e ruído."""
    w, h = 640, 420
    base = np.tile(np.linspace(40, 210, w), (h, 1)).astype(np.uint8)
    img = Image.fromarray(base)
    d = ImageDraw.Draw(img)
    d.ellipse((60, 60, 200, 200), fill=235)
    d.ellipse((90, 90, 170, 170), fill=40)
    d.rectangle((260, 50, 400, 190), fill=20)
    d.rectangle((285, 75, 375, 165), outline=240, width=6)
    for i in range(8):
        x0 = 440 + i * 22
        d.rectangle((x0, 50, x0 + 10, 190), fill=250 if i % 2 == 0 else 10)
    d.polygon([(80, 390), (180, 240), (280, 390)], fill=200)
    d.line([(320, 395), (600, 235)], fill=255, width=4)
    d.line([(320, 235), (600, 395)], fill=0, width=4)
    d.text((70, 215), "Aa Bb Cc 123", fill=255)
    return img


def _escura() -> Image.Image:
    """Cinza escura e com pouco contraste: ótima para log, gama e equalização."""
    arr = np.asarray(_padrao(), dtype=float)
    return Image.fromarray((12 + arr * 0.28).astype(np.uint8))


def _paisagem() -> Image.Image:
    """Colorida: pôr do sol com montanhas, para RGB, HSV e filtros em geral."""
    w, h = 640, 420
    t = np.linspace(0, 1, h).reshape(h, 1, 1)
    topo, base = np.array([28, 36, 104]), np.array([255, 166, 96])
    ceu = np.repeat(topo * (1 - t) + base * t, w, axis=1)
    img = Image.fromarray(ceu.astype(np.uint8))

    brilho = Image.new("RGB", (w, h), (0, 0, 0))
    ImageDraw.Draw(brilho).ellipse((350, 140, 530, 320), fill=(120, 70, 20))
    img = ImageChops.add(img, brilho.filter(ImageFilter.GaussianBlur(30)))

    d = ImageDraw.Draw(img)
    d.ellipse((394, 184, 486, 276), fill=(255, 232, 150))
    xs = np.arange(w)
    camadas = [
        (h * 0.60, 30, 70, (74, 52, 110)),
        (h * 0.72, 20, 45, (36, 80, 92)),
        (h * 0.88, 10, 30, (14, 42, 48)),
    ]
    for topo_y, amp, per, cor in camadas:
        ys = topo_y + amp * np.sin(xs / per) + amp * 0.4 * np.sin(xs / (per / 3) + 1)
        pts = [(0, h)] + [(int(x), int(y)) for x, y in zip(xs, ys)] + [(w, h)]
        d.polygon(pts, fill=cor)

    rng = np.random.default_rng(7)
    arr = np.asarray(img).astype(np.int16) + rng.normal(0, 2.5, (h, w, 3)).astype(np.int16)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


AMOSTRAS = [
    ("Pôr do sol", "Colorida (RGB). Boa para canais de cor e filtros.", _paisagem),
    ("Padrão de teste", "Tons de cinza. Boa para bordas, limiar e ruído.", _padrao),
    ("Imagem escura", "Tons de cinza, pouco contraste. Boa para log, gama e equalização.", _escura),
]


@lru_cache(maxsize=None)
def _amostra_cache(indice: int) -> Image.Image:
    return AMOSTRAS[indice][2]()


# ----------------------------------------------------------------------------
# Catálogo de processos: textos, parâmetros e regras de disponibilidade
# ----------------------------------------------------------------------------

CATEGORIAS = [
    dict(id="canais", nome="Canais de cor", icon="palette", aberta=False,
         dica="Separa a imagem colorida em camadas, uma para cada cor ou característica."),
    dict(id="intensidade", nome="Brilho e contraste", icon="tune", aberta=True,
         dica="Muda o quanto cada ponto é claro ou escuro, olhando um ponto de cada vez."),
    dict(id="suavizacao", nome="Suavização e limpeza", icon="blur_on", aberta=False,
         dica="Filtros que olham os pontos vizinhos para borrar detalhes e reduzir manchinhas."),
    dict(id="realce", nome="Realce e bordas", icon="auto_fix_high", aberta=False,
         dica="Deixam contornos e detalhes mais fortes, ou mostram onde estão as bordas."),
    dict(id="frequencia", nome="Filtros de frequência", icon="graphic_eq", aberta=False,
         dica="Separam a imagem entre detalhes finos e áreas lisas, como um equalizador de som."),
    dict(id="ruido", nome="Ruído", icon="grain", aberta=False,
         dica="Estraga a imagem de propósito com chuviscos, para testar os filtros de limpeza."),
]


def _slider(key, label, mn, mx, step, val, hint=""):
    return dict(key=key, label=label, tipo="slider", min=mn, max=mx, step=step, value=val, hint=hint)


JANELA = _slider("janela", "Tamanho da janela (pixels)", 3, 21, 2, 3,
                 "Quanto maior, mais vizinhos entram na conta e mais forte é o efeito.")
TIPO_FREQ = dict(key="tipo", label="Tipo de filtro", tipo="toggle",
                 opcoes=["Passa-baixa", "Passa-alta"], value="Passa-baixa",
                 hint="Passa-baixa borra. Passa-alta destaca detalhes e bordas.")
CORTE = _slider("corte", "Frequência de corte", 1, 200, 1, 30,
                "Valor pequeno corta quase tudo; valor grande deixa passar mais.")
PIPELINE_FREQ = (
    "Passo a passo: FFT 2D da imagem, centralização do espectro, multiplicação pela função de "
    "transferência H(u, v), transformada inversa e recorte ao tamanho original. D(u, v) é a "
    "distância de cada ponto ao centro do espectro e D0 é a frequência de corte."
)

PROCESSOS = [
    # ---- Canais de cor ----------------------------------------------------
    dict(id="rgb", cat="canais", nome="Decomposição RGB", modo="cor",
         dica="Separa a foto em três camadas em tons de cinza: quanto vermelho, quanto verde e quanto azul existe em cada ponto.",
         simples="Toda imagem colorida na tela é feita de três cores misturadas: vermelho, verde e azul. Aqui você vê cada uma separada, em tons de cinza. Quanto mais claro o ponto, mais daquela cor ele tem.",
         formula="R = img[:, :, 0]\nG = img[:, :, 1]\nB = img[:, :, 2]",
         tech="Cada pixel da imagem de 24 bits é um trio (R, G, B) com valores de 0 a 255. A decomposição extrai cada plano da matriz H × W × 3 e o exibe como uma imagem de 8 bits em escala de cinza.",
         params=[], saida_titulo="Canal R (vermelho)",
         extras=["Canal G (verde)", "Canal B (azul)"]),
    dict(id="hsv", cat="canais", nome="Decomposição HSV", modo="cor",
         dica="Separa a foto em matiz (a cor em si), saturação (o quanto a cor é viva) e valor (o quanto ela é clara).",
         simples="É outra forma de descrever cores. Matiz é a cor 'pura' (vermelho, verde, azul...). Saturação é o quanto ela é viva: sem saturação vira cinza. Valor é o brilho. Cada um aparece em tons de cinza.",
         formula="V = max(R, G, B)\nS = (V − min(R, G, B)) / V\nH = 60° · (posição do ponto na roda de cores)",
         tech="A conversão RGB para HSV normaliza os canais para [0, 1] e calcula V, S e H (0° a 360°). Para exibir, cada canal é reescalado para 0–255: H/360 · 255, S · 255 e V · 255.",
         params=[], saida_titulo="Matiz (H)", extras=["Saturação (S)", "Valor (V)"]),
    # ---- Brilho e contraste -----------------------------------------------
    dict(id="limiar", cat="intensidade", nome="Limiarização", modo="ambos",
         dica="Transforma a imagem em preto e branco puro: o que for mais claro que um valor de corte vira branco, o resto vira preto. Em imagem colorida, isso é feito em cada canal (R, G e B).",
         cor=dict(
             simples="Cada canal (vermelho, verde e azul) é comparado com o valor de corte k, de 0 a 255, separadamente. Em cada canal, o que for mais claro que k vira 255 e o resto vira 0. Por isso o resultado não é só preto e branco: sobram no máximo 8 cores (preto, branco, vermelho, verde, azul, amarelo, ciano e magenta).",
             formula="Para cada canal C (R, G e B):\ng_C(x, y) = 255,  se f_C(x, y) > k\ng_C(x, y) = 0,    caso contrário",
             tech="Operação ponto a ponto aplicada a cada canal de forma independente, o que gera 2³ = 8 combinações possíveis de cor. Para obter uma imagem realmente preta e branca, converta antes para tons de cinza."),
         simples="Você escolhe um valor de corte k, de 0 a 255. Pontos mais claros que k ficam brancos e os demais ficam pretos. Serve para separar um objeto do fundo.",
         formula="g(x, y) = 255,  se f(x, y) > k\ng(x, y) = 0,    caso contrário",
         tech="Operação ponto a ponto: cada pixel é comparado com k de forma independente dos vizinhos. O resultado é uma imagem binária representada em 8 bits (0 ou 255).",
         params=[_slider("k", "Limiar k", 0, 255, 1, 128, "Pontos acima desse valor viram branco.")]),
    dict(id="log", cat="intensidade", nome="Transformação logarítmica", modo="ambos",
         dica="Clareia as partes escuras da imagem, revelando detalhes que estavam escondidos nas sombras.",
         simples="Ótima para imagens muito escuras. A transformação logarítmica estica os tons escuros, que ganham bastante brilho, e comprime os claros, que mudam pouco. O ganho c controla a força do efeito.",
         formula="s = c · log(1 + r)\n(r = intensidade original, de 0 a 255;  s = nova intensidade)",
         tech="Transformação de intensidade ponto a ponto. O +1 evita log(0). O resultado é limitado ao intervalo [0, 255]. Um valor usual é c = 255 / log(1 + 255) ≈ 46, que aproveita toda a faixa de saída.",
         params=[_slider("c", "Ganho c", 1, 100, 0.5, 46, "Em torno de 46 usa toda a faixa de preto a branco.")]),
    dict(id="potencia", cat="intensidade", nome="Transformação de potência (gama)", modo="ambos",
         dica="Ajusta brilho e contraste com uma curva: gama menor que 1 clareia a imagem, maior que 1 escurece.",
         simples="Usa uma curva ajustável. Com gama (γ) menor que 1, os tons escuros ficam mais claros. Com γ maior que 1, a imagem escurece e os tons claros ganham destaque. O ganho c multiplica o resultado.",
         formula="s = c · r^γ\n(com r normalizado entre 0 e 1)",
         tech="Também chamada de correção gama. As intensidades são normalizadas para [0, 1], elevadas a γ, multiplicadas por c e reescaladas para [0, 255]. Com c = 1 e γ = 1 a imagem não muda.",
         params=[_slider("c", "Ganho c", 0.1, 3, 0.05, 1, "Multiplica o resultado final."),
                 _slider("gama", "Gama (γ)", 0.1, 5, 0.05, 1, "Menor que 1 clareia, maior que 1 escurece.")]),
    dict(id="equaliza", cat="intensidade", nome="Equalização de histograma", modo="cinza",
         dica="Espalha melhor os tons de cinza para aumentar o contraste. Útil em imagens 'lavadas' ou escuras demais.",
         simples="Quando a maioria dos pontos tem tons parecidos, a imagem parece sem vida. A equalização redistribui os tons para usar toda a faixa de preto a branco. Mais abaixo, o comparativo mostra quantos pontos existem em cada tom, antes e depois.",
         formula="s_k = (L − 1) · Σ p(r_j),  j = 0..k\np(r_j) = n_j / (M · N),   L = 256",
         tech="Calcula o histograma normalizado, a sua soma acumulada (CDF) e usa a CDF como função de mapeamento de intensidade. O resultado é arredondado para inteiros de 0 a 255. Só faz sentido em imagens de um único canal (escala de cinza).",
         params=[]),
    dict(id="fatia", cat="intensidade", nome="Fatiamento por intensidade", modo="ambos",
         dica="Destaca só uma faixa de tons que você escolher e mantém ou apaga o resto. Em imagem colorida, a faixa vale para cada canal (R, G e B).",
         cor=dict(
             simples="Você define uma faixa de tons, de A até B, e ela vale para cada canal (R, G e B) separadamente. Em cada canal, valores dentro da faixa viram 255; os de fora são mantidos ou viram 0. Por isso as cores da imagem mudam: o destaque aparece colorido, e não só branco.",
             formula="Para cada canal C (R, G e B):\ng_C = 255,  se A ≤ f_C ≤ B\ng_C = f_C (fundo preservado)  ou  0 (fundo zerado),  caso contrário",
             tech="Operação ponto a ponto com duas comparações, feita em cada canal de forma independente. A opção de fundo escolhe entre g = f e g = 0 fora do intervalo [A, B]."),
         simples="Você define uma faixa de tons, de A até B. Pontos dentro da faixa ficam brancos, em destaque. Os de fora podem ser mantidos como estavam ou virar preto.",
         formula="g = 255,  se A ≤ f ≤ B\ng = f (fundo preservado)  ou  0 (fundo zerado),  caso contrário",
         tech="Operação ponto a ponto com duas comparações. A opção de fundo escolhe entre g = f e g = 0 fora do intervalo [A, B].",
         params=[dict(key="faixa", label="Faixa de interesse [A, B]", tipo="range", min=0, max=255,
                      value={"min": 80, "max": 170}, hint="Tons dentro da faixa são destacados."),
                 dict(key="preservar", label="Preservar o fundo", tipo="switch", value=True,
                      hint="Desligado: o que está fora da faixa vira preto.")]),
    # ---- Suavização e limpeza ---------------------------------------------
    dict(id="gauss", cat="suavizacao", nome="Média gaussiana", modo="ambos",
         dica="Borra a imagem de forma suave, dando mais peso aos pontos mais próximos. Reduz chuviscos e detalhes finos.",
         simples="Cada ponto vira uma média dos vizinhos, mas os mais próximos pesam mais. O desvio padrão σ controla o quanto borra: σ maior, mais borrado. A janela define quantos vizinhos entram na conta.",
         formula="g = f ∗ w\nw(i, j) = K · exp(−(i² + j²) / (2σ²))",
         tech="Convolução espacial com um kernel gaussiano discreto n × n, normalizado para somar 1. Janelas muito pequenas em relação a σ truncam a gaussiana. Uma regra comum é n ≈ 6σ + 1.",
         params=[_slider("sigma", "Desvio padrão σ", 0.5, 10, 0.1, 1.5, "Controla o quanto a imagem borra."), JANELA]),
    dict(id="mediana", cat="suavizacao", nome="Filtro de mediana", modo="ambos",
         dica="Troca cada ponto pelo valor do meio entre os vizinhos. Ótimo para tirar pontinhos pretos e brancos sem borrar muito as bordas.",
         simples="Para cada ponto, olhamos a janela de vizinhos, ordenamos do mais escuro ao mais claro e escolhemos o do meio. Pontos isolados muito diferentes dos vizinhos, que costumam ser ruído, são descartados.",
         formula="g(x, y) = mediana{ f(s, t) : (s, t) na janela n × n }",
         tech="Filtro não linear de estatística de ordem; não é uma convolução. Preserva bordas melhor que a média e é especialmente eficaz contra ruído sal e pimenta.",
         params=[JANELA]),
    dict(id="minimo", cat="suavizacao", nome="Filtro de mínimo", modo="ambos",
         dica="Escurece a imagem: cada ponto assume o menor valor entre os vizinhos. Engrossa as partes escuras.",
         simples="Cada ponto é substituído pelo mais escuro da vizinhança. Manchas claras pequenas somem e as áreas escuras crescem. Remove bem o ruído do tipo 'sal' (pontos brancos).",
         formula="g(x, y) = min{ f(s, t) : (s, t) na janela n × n }",
         tech="Filtro de estatística de ordem, equivalente à erosão em tons de cinza com elemento estruturante quadrado. Amplifica o ruído do tipo pimenta.",
         params=[JANELA]),
    dict(id="maximo", cat="suavizacao", nome="Filtro de máximo", modo="ambos",
         dica="Clareia a imagem: cada ponto assume o maior valor entre os vizinhos. Engrossa as partes claras.",
         simples="Cada ponto é substituído pelo mais claro da vizinhança. Pontinhos escuros somem e as áreas claras crescem. Remove bem o ruído do tipo 'pimenta' (pontos pretos).",
         formula="g(x, y) = max{ f(s, t) : (s, t) na janela n × n }",
         tech="Filtro de estatística de ordem, equivalente à dilatação em tons de cinza com elemento estruturante quadrado. Amplifica o ruído do tipo sal.",
         params=[JANELA]),
    dict(id="mediana_adapt", cat="suavizacao", nome="Mediana adaptativa", modo="ambos",
         dica="Uma mediana mais esperta: aumenta a janela só onde precisa, removendo muito ruído sem borrar o resto.",
         simples="Começa com uma janela pequena. Se o valor do meio parece ruído, a janela cresce até um tamanho máximo. Se o ponto atual parece ruído, ele é trocado pela mediana; se não, é mantido como está.",
         formula="Nível A:  A1 = zmed − zmin,  A2 = zmed − zmax\n  se A1 > 0 e A2 < 0, vá ao nível B; senão aumente a janela\nNível B:  B1 = z − zmin,  B2 = z − zmax\n  se B1 > 0 e B2 < 0, saída = z; senão saída = zmed",
         tech="Algoritmo clássico de Gonzalez & Woods: a janela cresce de 3 × 3 até S_max. Preserva detalhes e remove ruído impulsivo mesmo em densidades altas, onde a mediana comum falha. Se a janela chegar a S_max sem resolver, o pixel é mantido.",
         params=[_slider("smax", "Tamanho máximo da janela", 3, 31, 2, 7, "A janela só cresce até esse limite.")]),
    # ---- Realce e bordas ---------------------------------------------------
    dict(id="agucamento", cat="realce", nome="Máscara de aguçamento", modo="ambos",
         dica="Deixa os detalhes e contornos mais nítidos, como se a foto tivesse mais foco.",
         simples="Primeiro borramos a imagem. A diferença entre a original e a borrada guarda só os detalhes finos. Somamos esses detalhes de volta, multiplicados por um ganho k: quanto maior, mais nítida (e mais exagerada) fica a imagem.",
         formula="máscara = f − f_borrada\ng = f + k · máscara",
         tech="Com k = 1 é a máscara de nitidez (unsharp masking); com k > 1, é o high-boost. A versão borrada usa suavização com janela n × n. O resultado é limitado a [0, 255].",
         params=[_slider("k", "Ganho k", 0, 5, 0.1, 1, "0 não muda nada; valores altos exageram."), JANELA]),
    dict(id="laplaciano", cat="realce", nome="Realce por Laplaciano", modo="ambos",
         dica="Destaca onde a imagem muda rápido (bordas e detalhes) e soma isso à original para dar mais nitidez.",
         simples="O Laplaciano mede quão rápido o brilho muda ao redor de cada ponto. Em regiões lisas dá zero; em bordas dá valores altos. Somar o Laplaciano à imagem realça os contornos.",
         formula="∇²f = (soma dos n² − 1 vizinhos) − (n² − 1) · f(x, y)\n(3 × 3: vizinhos = 1 e centro = −8)\ng = f − ∇²f      (centro negativo, logo c = −1)",
         tech="Filtragem espacial com um kernel de pesos 1 e centro −(n² − 1). A soma dos pesos é zero, então áreas lisas dão 0. Como o centro é negativo, usa-se c = −1 (subtrai-se o Laplaciano). O Laplaciano ajustado é reescalado para 0–255 só para visualização.",
         params=[_slider("janela", "Tamanho da janela (pixels)", 3, 9, 2, 3,
                         "Quanto maior, mais vizinhos entram na conta.")],
         extras=["Laplaciano (ajustado)"]),
    dict(id="sobel", cat="realce", nome="Gradiente de Sobel", modo="ambos",
         dica="Mostra onde estão as bordas: claras sobre fundo escuro.",
         cor=dict(
             simples="O gradiente mede a força com que o brilho muda. O filtro de Sobel calcula essa mudança na horizontal e na vertical e junta as duas, em cada canal (R, G e B) separadamente. Bordas fortes ficam claras e áreas lisas ficam escuras; as bordas aparecem coloridas conforme o canal em que a mudança acontece."),
         simples="O gradiente mede a força com que o brilho muda. O filtro de Sobel calcula essa mudança na horizontal e na vertical e junta as duas: bordas fortes ficam claras, áreas lisas ficam escuras.",
         formula="Gx = [[−1, 0, 1], [−2, 0, 2], [−1, 0, 1]] ∗ f\nGy = [[−1, −2, −1], [0, 0, 0], [1, 2, 1]] ∗ f\n|∇f| = √(Gx² + Gy²)",
         tech="Convoluções com os kernels de Sobel, que combinam uma derivada numa direção com suavização na direção perpendicular. A magnitude é reescalada para 0–255. Janelas maiores usam o Sobel estendido.",
         params=[_slider("janela", "Tamanho da janela (pixels)", 3, 7, 2, 3,
                         "Quanto maior, mais suave e grossa a borda.")],
         extras=["Gradiente em x (Gx)", "Gradiente em y (Gy)"]),
    # ---- Filtros de frequência ---------------------------------------------
    dict(id="gauss_freq", cat="frequencia", nome="Gaussiano (frequência)", modo="ambos",
         dica="Trabalha com a receita de detalhes da imagem: passa-baixa deixa só o suave, passa-alta deixa só os detalhes finos.",
         simples="Toda imagem pode ser vista como a soma de variações lentas (áreas lisas) e rápidas (bordas e texturas). O passa-baixa deixa passar só as lentas e borra a imagem. O passa-alta deixa passar só as rápidas e destaca bordas. A frequência de corte define onde fica a divisão.",
         formula="H_baixa(u, v) = exp(−D²(u, v) / (2·D0²))\nH_alta(u, v)  = 1 − H_baixa(u, v)\nG(u, v) = H(u, v) · F(u, v)",
         tech=PIPELINE_FREQ, params=[TIPO_FREQ, CORTE], extras=["Espectro de magnitude (log)"]),
    dict(id="butterworth", cat="frequencia", nome="Butterworth (frequência)", modo="ambos",
         dica="Parecido com o gaussiano de frequência, mas você controla quão brusco é o corte pela ordem do filtro.",
         simples="Funciona como o filtro gaussiano de frequência, com uma diferença: a ordem n define o quão brusca é a transição. Ordens baixas dão transição suave. Ordens altas se aproximam de um corte seco, que pode criar ondulações 'fantasma' ao redor das bordas.",
         formula="H_baixa(u, v) = 1 / (1 + (D / D0)^(2n))\nH_alta(u, v)  = 1 / (1 + (D0 / D)^(2n))",
         tech=PIPELINE_FREQ,
         params=[TIPO_FREQ, CORTE, _slider("ordem", "Ordem n", 1, 10, 1, 2, "Maior ordem, corte mais seco.")],
         extras=["Espectro de magnitude (log)"]),
    # ---- Ruído -------------------------------------------------------------
    dict(id="ruido_gauss", cat="ruido", nome="Ruído gaussiano", modo="ambos",
         dica="Adiciona um chuvisco aleatório e fino sobre toda a imagem, como numa foto tirada com pouca luz.",
         simples="Soma um valor aleatório a cada ponto. A maioria das variações é pequena e poucas são grandes, formando uma curva em sino. O desvio padrão controla a intensidade do chuvisco e a média desloca o brilho geral.",
         formula="g(x, y) = f(x, y) + η,    η ~ N(μ, σ²)",
         tech="η é sorteado de forma independente em cada pixel a partir de uma distribuição normal com média μ e desvio σ. O resultado é saturado (clipping) em [0, 255].",
         params=[_slider("sigma", "Intensidade (desvio padrão σ)", 0, 100, 1, 20, "Maior, mais chuvisco."),
                 _slider("media", "Média μ", -50, 50, 1, 0, "Diferente de zero escurece ou clareia a imagem toda.")]),
    dict(id="sal", cat="ruido", nome="Ruído sal", modo="ambos",
         dica="Espalha pontinhos brancos aleatórios, como grãos de sal sobre a imagem. Em imagem colorida, os pontos aparecem coloridos.",
         cor=dict(
             simples="Uma fração dos pontos, escolhida ao acaso, é afetada. Em imagem colorida o sorteio é feito em cada canal separadamente: o ponto afetado tem um canal em 255 e aparece como um pontinho colorido, e não necessariamente branco.",
             formula="Para cada canal C de cada pixel:\ng_C = 255  com probabilidade Ps\ng_C = f_C  com probabilidade 1 − Ps",
             tech="Ruído impulsivo unipolar, sorteado de forma independente por pixel e por canal. O pixel só vira branco puro quando os três canais são sorteados juntos (probabilidade Ps³)."),
         simples="Uma fração dos pontos, escolhida ao acaso, vira branco puro. O resto não muda.",
         formula="g = 255  com probabilidade Ps\ng = f    com probabilidade 1 − Ps",
         tech="Ruído impulsivo unipolar. Cada pixel é sorteado de forma independente.",
         params=[_slider("ps", "Pontos afetados (%)", 0, 50, 0.5, 5, "Porcentagem de pixels que viram branco.")]),
    dict(id="pimenta", cat="ruido", nome="Ruído pimenta", modo="ambos",
         dica="Espalha pontinhos pretos aleatórios, como pimenta sobre a imagem. Em imagem colorida, os pontos aparecem coloridos.",
         cor=dict(
             simples="Uma fração dos pontos, escolhida ao acaso, é afetada. Em imagem colorida o sorteio é feito em cada canal separadamente: o ponto afetado tem um canal em 0 e aparece como um pontinho de outra cor, e não necessariamente preto.",
             formula="Para cada canal C de cada pixel:\ng_C = 0    com probabilidade Pp\ng_C = f_C  com probabilidade 1 − Pp",
             tech="Ruído impulsivo unipolar, sorteado de forma independente por pixel e por canal. O pixel só vira preto puro quando os três canais são sorteados juntos (probabilidade Pp³)."),
         simples="Uma fração dos pontos, escolhida ao acaso, vira preto puro. O resto não muda.",
         formula="g = 0  com probabilidade Pp\ng = f  com probabilidade 1 − Pp",
         tech="Ruído impulsivo unipolar. Cada pixel é sorteado de forma independente.",
         params=[_slider("pp", "Pontos afetados (%)", 0, 50, 0.5, 5, "Porcentagem de pixels que viram preto.")]),
    dict(id="sal_pimenta", cat="ruido", nome="Ruído sal e pimenta", modo="ambos",
         dica="Mistura pontinhos brancos (sal) e pretos (pimenta) espalhados ao acaso. Em imagem colorida, os pontos aparecem coloridos.",
         cor=dict(
             simples="Uma fração dos pontos é afetada. Em imagem colorida o sorteio é feito em cada canal separadamente: no mesmo pixel, um canal pode virar 255 (sal) e outro 0 (pimenta). Por isso os pontos aparecem coloridos, e não só brancos e pretos. Você controla a quantidade de cada um.",
             formula="Para cada canal C de cada pixel:\ng_C = 255  com probabilidade Ps\ng_C = 0    com probabilidade Pp\ng_C = f_C  com probabilidade 1 − Ps − Pp",
             tech="Ruído impulsivo bipolar, sorteado de forma independente por pixel e por canal. Ps e Pp podem ser diferentes; quando são iguais, o ruído é simétrico."),
         simples="Uma fração dos pontos vira branco e outra fração vira preto, todos sorteados ao acaso. Você controla a quantidade de cada um, o que muda a distribuição do ruído.",
         formula="g = 255  com probabilidade Ps\ng = 0    com probabilidade Pp\ng = f    com probabilidade 1 − Ps − Pp",
         tech="Ruído impulsivo bipolar. Ps e Pp podem ser diferentes; quando são iguais, o ruído é simétrico.",
         params=[_slider("ps", "Sal Ps (%)", 0, 50, 0.5, 3, "Porcentagem de pixels brancos."),
                 _slider("pp", "Pimenta Pp (%)", 0, 50, 0.5, 3, "Porcentagem de pixels pretos.")]),
]
PROC_POR_ID = {p["id"]: p for p in PROCESSOS}

# Em imagens coloridas, os processos "ambos" são aplicados em cada canal (R, G e B). Quando o
# processo não tem texto próprio para RGB (campo `cor`), acrescentamos esta observação.
NOTA_COR_SIMPLES = " Em imagens coloridas, o processo é aplicado em cada canal (R, G e B) separadamente."
NOTA_COR_TECH = " Em imagens RGB, a operação é feita em cada canal separadamente."


def textos(p: dict, colorida: bool) -> tuple[str, str, str]:
    """Devolve (explicação simples, fórmula, explicação técnica) para o tipo de imagem atual."""
    if not (colorida and p["modo"] == "ambos"):
        return p["simples"], p["formula"], p["tech"]
    cor = p.get("cor", {})
    return (cor.get("simples", p["simples"] + NOTA_COR_SIMPLES),
            cor.get("formula", p["formula"]),
            cor.get("tech", p["tech"] + NOTA_COR_TECH))


# ----------------------------------------------------------------------------
# Utilitários
# ----------------------------------------------------------------------------


# Maior lado (em pixels) da imagem enviada ao navegador. Até esse tamanho, o valor de pixel
# mostrado ao passar o mouse é EXATO; imagens maiores são reduzidas só para exibição.
MAX_EXIBICAO = 2000
DICA_LEITURA = "Passe o mouse na imagem para ler o pixel."


def img_uri(img: Image.Image, max_side: int | None = None) -> str:
    """Converte imagem PIL em data URI (reduzida só para exibir na tela)."""
    im = img
    if max_side and max(im.size) > max_side:
        im = im.copy()
        im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def normalizar(img: Image.Image) -> tuple[Image.Image, str | None]:
    """Garante cinza 8 bits ('L') ou RGB 24 bits. Devolve a imagem e um aviso, se converteu."""
    if img.mode in ("L", "RGB"):
        return img, None
    if img.mode in ("1", "LA", "I", "I;16", "F"):
        return img.convert("L"), "A imagem foi convertida para tons de cinza de 8 bits."
    return img.convert("RGB"), "A imagem foi convertida para RGB de 24 bits."


async def ler_upload(e) -> tuple[bytes, str]:
    """Funciona nas versões 2.x e 3.x do NiceGUI."""
    if hasattr(e, "file"):  # NiceGUI 3.x
        return await e.file.read(), e.file.name
    return e.content.read(), e.name  # NiceGUI 2.x


# ----------------------------------------------------------------------------
# Estilo e scripts da página
# ----------------------------------------------------------------------------

COR_CANAL = {"Cinza": "#5A5C82", "Vermelho": "#E5484D", "Verde": "#2FA84F", "Azul": "#3E63DD"}


def _como_array(img: Image.Image) -> np.ndarray:
    return np.asarray(img if img.mode in ("L", "RGB") else img.convert("L"))


def histogramas(img: Image.Image) -> dict[str, np.ndarray]:
    """Quantidade de pixels por intensidade (0 a 255): um histograma se for cinza, três se for RGB."""
    a = _como_array(img)
    if a.ndim == 2:
        return {"Cinza": np.bincount(a.ravel(), minlength=256)}
    return {nome: np.bincount(a[..., i].ravel(), minlength=256)
            for i, nome in enumerate(("Vermelho", "Verde", "Azul"))}


def estatisticas(img: Image.Image) -> tuple[float, float, float, float]:
    """Mínimo, máximo, média e desvio padrão do brilho (tons de cinza)."""
    a = np.asarray(img.convert("L"), dtype=float)
    return a.min(), a.max(), a.mean(), a.std()


def opcoes_histograma(img: Image.Image, animar: bool = False) -> dict:
    series = [
        {"name": nome, "type": "line", "data": h.tolist(), "showSymbol": False,
         "lineStyle": {"width": 1.5, "color": COR_CANAL[nome]}, "itemStyle": {"color": COR_CANAL[nome]},
         "areaStyle": {"opacity": 0.25, "color": COR_CANAL[nome]}}
        for nome, h in histogramas(img).items()
    ]
    return {
        "animation": animar, "animationDuration": 1800, "animationEasing": "cubicInOut",
        "grid": {"left": 64, "right": 16, "top": 32, "bottom": 48},
        "legend": {"show": len(series) > 1, "top": 0},
        "tooltip": {"trigger": "axis"},
        "xAxis": {"type": "category", "data": list(range(256)), "name": "Intensidade (0 a 255)",
                  "nameLocation": "middle", "nameGap": 30, "axisLabel": {"interval": 63}},
        "yAxis": {"type": "value", "name": "Pixels", "nameLocation": "end"},
        "series": series,
    }


HEAD_HTML = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,800&family=Figtree:wght@400;500;700&family=JetBrains+Mono:wght@400&display=swap" rel="stylesheet">
<style>
:root{--ink:#17143A;--paper:#ECEFF7;--line:#D3D8EA;--muted:#5A5C82;--mag:#D61F73;--stage:#0F0D26;
  --head:'Bricolage Grotesque','Segoe UI',system-ui,sans-serif;--mono:'JetBrains Mono',ui-monospace,Consolas,monospace}
body{background:var(--paper);font-family:'Figtree','Segoe UI',system-ui,sans-serif;color:var(--ink)}
.nicegui-content{padding:0!important;gap:0!important;align-items:stretch!important}
.wrap{width:100%;max-width:1240px;margin:0 auto;padding-left:24px;padding-right:24px}
.muted{color:var(--muted)}

/* topo */
.hero{background:var(--ink);color:#fff;border-bottom:6px solid;
  border-image:linear-gradient(90deg,#E5484D 0 33.33%,#2FA84F 33.33% 66.66%,#3E63DD 66.66% 100%) 1}
.hero .wrap{padding-top:34px;padding-bottom:26px;text-align:center}
.lab-title{font-family:var(--head);font-weight:800;font-size:clamp(2.5rem,6vw,4.4rem);line-height:1;
  letter-spacing:-.02em;color:#fff}
.lab-sub-name{font-family:var(--head);font-weight:800;font-size:1.5rem;margin-top:18px;color:#fff}
.lab-sub{font-size:1.12rem;line-height:1.6;max-width:70ch;color:#DADCF6;margin:10px auto 0}
.tech{margin:16px auto 0;text-align:left;max-width:860px;background:rgba(255,255,255,.07);border-radius:12px;color:#fff}
.tech .q-item{color:#fff}
.tech-formula{font-family:var(--mono);white-space:pre-wrap;background:rgba(0,0,0,.3);padding:12px 14px;
  border-radius:8px;font-size:.9rem;line-height:1.6;color:#F4F5FF}
.tech-texto{line-height:1.65;color:#DADCF6;max-width:72ch;margin-top:10px}

/* envio de imagem */
.dropzone{width:100%;border:2px dashed #9AA1CF;border-radius:22px;background:#fff;padding:54px 24px;
  display:flex;flex-direction:column;align-items:center;gap:8px;cursor:pointer;text-align:center;
  transition:border-color .15s,background .15s}
.dropzone:hover,.dropzone.dz-over{border-color:var(--mag);background:#FFF5FA}
.dz-titulo{font-family:var(--head);font-weight:800;font-size:1.7rem}
.sec-titulo{font-family:var(--head);font-weight:800;font-size:1.25rem;text-align:center;width:100%}
.amostra{width:230px;background:#fff;border:1px solid var(--line);border-radius:14px;overflow:hidden;cursor:pointer;transition:border-color .15s}
.amostra:hover,.amostra:focus-visible{border-color:var(--mag);outline:none}
.amostra-nome{font-weight:700;padding:10px 12px 0}
.amostra-desc{color:var(--muted);font-size:.88rem;line-height:1.4;padding:2px 12px 12px}

/* área de trabalho */
.work{display:flex;gap:24px;align-items:flex-start;width:100%}
.rail{width:300px;flex:none}
.rail-titulo{font-family:var(--head);font-weight:800;font-size:1.25rem;margin:0 0 8px 14px}
.cat-head{display:flex;align-items:center;gap:10px;padding:12px 14px;border-radius:12px;cursor:pointer;font-weight:700;width:100%}
.cat-head:hover,.cat-head:focus-visible{background:#fff;outline:none}
.proc{padding:9px 14px 9px 46px;border-radius:10px;cursor:pointer;font-weight:500;line-height:1.3}
.proc:hover,.proc:focus-visible{background:#fff;outline:none}
.proc-ativo,.proc-ativo:hover{background:var(--ink);color:#fff}
.proc-off{opacity:.42;cursor:not-allowed}
.main{flex:1;min-width:0;display:flex;flex-direction:column;gap:20px}
.infobar{display:flex;align-items:center;gap:12px;flex-wrap:wrap;background:#fff;border:1px solid var(--line);border-radius:14px;padding:8px 14px}
.painel{background:#fff;border:1px solid var(--line);border-radius:16px;padding:18px;width:100%}
.painel-titulo{font-family:var(--head);font-weight:800;font-size:1.2rem;margin-bottom:10px}
.duas{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px;align-items:start;width:100%}
.palco{background:var(--stage);border-radius:12px;height:340px;display:flex;align-items:center;justify-content:center;overflow:hidden}
.palco-vazio{color:#B9BCE0;padding:24px;text-align:center;line-height:1.5}
.params{display:flex;flex-wrap:wrap;gap:18px 36px;width:100%}
.param{width:min(100%,300px);display:flex;flex-direction:column;gap:4px}
.param .q-slider,.param .q-range{margin-top:22px}
.param-nome{font-weight:700}
.param-dica{color:var(--muted);font-size:.88rem;line-height:1.4}
.q-tooltip{font-size:.9rem;line-height:1.45;background:var(--ink);padding:10px 12px}
@media (max-width:900px){.work{flex-direction:column}.rail{width:100%}.duas{grid-template-columns:minmax(0,1fr)}}
.rv-wrap{position:relative;display:inline-block;line-height:0;max-width:100%}
.palco canvas{display:block;max-width:100%;max-height:340px}
.leitura{margin-top:10px;font-family:var(--mono);font-size:.88rem;color:var(--muted);min-height:1.5em;
  white-space:pre;overflow:hidden;text-overflow:ellipsis;text-align:left}
.secao{display:flex;flex-direction:column;gap:12px;width:100%}
.secao-titulo{font-family:var(--head);font-weight:800;font-size:1.25rem}
.scan{display:none;position:absolute;top:0;bottom:0;left:0;width:3px;background:var(--mag);
  box-shadow:0 0 14px 3px rgba(214,31,115,.7);pointer-events:none}
.rv-go .rv-img{animation:rv 1.8s ease-in-out}
.rv-go .scan{display:block;animation:bar 1.8s ease-in-out forwards}
@keyframes rv{from{clip-path:inset(0 100% 0 0)}to{clip-path:inset(0 0 0 0)}}
@keyframes bar{0%{left:0;opacity:1}92%{opacity:1}100%{left:calc(100% - 3px);opacity:0}}
@media (prefers-reduced-motion:reduce){*{transition:none!important;animation:none!important}}
</style>
"""

# Arrastar, soltar e colar (Ctrl+V): repassa o arquivo para o componente de upload.
JS_GLOBAL = """
<script>
window.labUploadId = null;
function labEnviar(files){
  if (!files || !files.length || window.labUploadId === null) return;
  getElement(window.labUploadId).$refs.qRef.addFiles([files[0]]);
}
function labMarcar(el){
  document.querySelectorAll('.dropzone').forEach(z => z.classList.toggle('dz-over', z === el));
}
document.addEventListener('dragover', e => {
  e.preventDefault();
  labMarcar(e.target.closest ? e.target.closest('.dropzone') : null);
});
document.addEventListener('dragleave', e => { if (!e.relatedTarget) labMarcar(null); });
document.addEventListener('drop', e => {
  e.preventDefault(); labMarcar(null);
  if (e.dataTransfer) labEnviar(e.dataTransfer.files);
});
document.addEventListener('paste', e => { if (e.clipboardData) labEnviar(e.clipboardData.files); });

// ---- Desenha uma imagem em um <canvas> e mostra o valor do pixel sob o mouse ----
const LAB_DICA = 'Passe o mouse na imagem para ler o pixel.';
function labAguardar(id){
  return new Promise(resolve => {
    let tentativas = 90;
    const tentar = () => {
      const el = getHtmlElement(id);
      if (el) resolve(el);
      else if (tentativas-- > 0) requestAnimationFrame(tentar);
      else resolve(null);
    };
    tentar();
  });
}
async function labDesenhar(idCanvas, idLeitura, uri, modo, idCaixa){
  const canvas = await labAguardar(idCanvas);
  const leitura = await labAguardar(idLeitura);
  const caixa = (idCaixa === null || idCaixa === undefined) ? null : await labAguardar(idCaixa);
  if (!canvas || !leitura) return;
  const imagem = new Image();
  imagem.onload = () => {
    canvas.width = imagem.naturalWidth;
    canvas.height = imagem.naturalHeight;
    const ctx = canvas.getContext('2d', {willReadFrequently: true});
    ctx.drawImage(imagem, 0, 0);
    leitura.textContent = LAB_DICA;
    canvas.onmousemove = e => {
      const r = canvas.getBoundingClientRect();
      const x = Math.min(canvas.width - 1, Math.max(0, Math.floor((e.clientX - r.left) * canvas.width / r.width)));
      const y = Math.min(canvas.height - 1, Math.max(0, Math.floor((e.clientY - r.top) * canvas.height / r.height)));
      const p = ctx.getImageData(x, y, 1, 1).data;
      leitura.textContent = (modo === 'L')
        ? 'x ' + x + '   y ' + y + '   |   Intensidade ' + p[0]
        : 'x ' + x + '   y ' + y + '   |   R ' + p[0] + '   G ' + p[1] + '   B ' + p[2];
    };
    canvas.onmouseleave = () => { leitura.textContent = LAB_DICA; };
    if (caixa) {  // reinicia a animação da barra de varredura
      caixa.classList.remove('rv-go');
      void caixa.offsetWidth;
      caixa.classList.add('rv-go');
    }
  };
  imagem.src = uri;
}
</script>
"""

TIP = 'anchor="center right" self="center left" max-width="300px"'


# ----------------------------------------------------------------------------
# Página
# ----------------------------------------------------------------------------


@ui.page("/")
def index():
    ui.colors(primary="#D61F73", secondary="#17143A", accent="#0F9FB2")
    ui.add_head_html(HEAD_HTML)
    ui.add_body_html(JS_GLOBAL)

    state = {"img": None, "nome": "", "proc": None, "params": {}, "saida": None,
             "historico": [], "etapas": []}
    itens: dict[str, ui.element] = {}
    dicas: dict[str, ui.tooltip] = {}

    # ---------- lógica ----------
    def disponivel(p) -> bool:
        if state["img"] is None:
            return True
        modo_img = "cinza" if state["img"].mode == "L" else "cor"
        return p["modo"] in ("ambos", modo_img)

    def motivo(p) -> str:
        if p["modo"] == "cor":
            return "Indisponível: só funciona com imagens coloridas."
        return "Indisponível: só funciona com imagens em escala de cinza."

    def atualizar_disponibilidade():
        for p in PROCESSOS:
            ok = disponivel(p)
            if ok:
                itens[p["id"]].classes(remove="proc-off")
                dicas[p["id"]].set_text(p["dica"])
            else:
                itens[p["id"]].classes(add="proc-off")
                dicas[p["id"]].set_text(p["dica"] + " " + motivo(p))
        if state["proc"] is not None and not disponivel(state["proc"]):
            desselecionar()
        else:
            atualizar_textos()

    def atualizar_textos():
        """Mostra no topo a explicação que combina com o tipo da imagem (cinza ou colorida)."""
        p, img = state["proc"], state["img"]
        if p is None:
            return
        simples, formula, tecnico = textos(p, img is not None and img.mode != "L")
        subtitulo.set_text(simples)
        tech_formula.set_text(formula)
        tech_texto.set_text(tecnico)

    def desselecionar():
        state["proc"] = None
        for el in itens.values():
            el.classes(remove="proc-ativo")
        sub_nome.set_visibility(False)
        subtitulo.set_text(SUBTITULO_PADRAO)
        tech.set_visibility(False)
        painel_titulo.set_text("Parâmetros")
        vazio_params.set_visibility(True)
        params_box.clear()
        acoes.set_visibility(False)
        limpar_saida()

    def limpar_saida():
        state["saida"] = None
        saida_wrap.set_visibility(False)
        saida_vazio.set_visibility(True)
        saida_titulo.set_text("Imagem de saída")
        extras_box.clear()
        extras_card.set_visibility(False)
        comp_box.clear()
        comp_card.set_visibility(False)
        btn_salvar.set_enabled(False)
        btn_continuar.set_enabled(False)

    def selecionar(p):
        if not disponivel(p):
            ui.notify(motivo(p), type="warning")
            return
        state["proc"] = p
        state["params"] = {x["key"]: x["value"] for x in p["params"]}
        for pid, el in itens.items():
            if pid == p["id"]:
                el.classes(add="proc-ativo")
            else:
                el.classes(remove="proc-ativo")
        sub_nome.set_text(p["nome"])
        sub_nome.set_visibility(True)
        atualizar_textos()
        tech.set_visibility(True)
        painel_titulo.set_text(f"Parâmetros: {p['nome']}")
        construir_parametros(p)
        limpar_saida()

    def definir(chave):
        def _set(e):
            state["params"][chave] = e.value
        return _set

    def construir_parametros(p):
        params_box.clear()
        vazio_params.set_visibility(False)
        acoes.set_visibility(True)
        with params_box:
            if not p["params"]:
                ui.label("Este processo não tem parâmetros para ajustar.").classes("muted")
            for x in p["params"]:
                with ui.element("div").classes("param"):
                    if x["tipo"] == "slider":
                        ui.label(x["label"]).classes("param-nome")
                        ui.slider(min=x["min"], max=x["max"], step=x["step"], value=x["value"],
                                  on_change=definir(x["key"])).props("label-always color=primary")
                    elif x["tipo"] == "range":
                        ui.label(x["label"]).classes("param-nome")
                        ui.range(min=x["min"], max=x["max"], step=1, value=x["value"],
                                 on_change=definir(x["key"])).props("label-always color=primary")
                    elif x["tipo"] == "toggle":
                        ui.label(x["label"]).classes("param-nome")
                        ui.toggle(x["opcoes"], value=x["value"], on_change=definir(x["key"])).props(
                            "no-caps unelevated toggle-color=primary")
                    elif x["tipo"] == "switch":
                        ui.switch(x["label"], value=x["value"], on_change=definir(x["key"]))
                    if x.get("hint"):
                        ui.label(x["hint"]).classes("param-dica")

    async def aplicar():
        p, img = state["proc"], state["img"]
        if p is None or img is None:
            return
        btn_aplicar.props("loading")
        try:
            # roda o back-end em outra thread para a tela não travar nos filtros mais pesados
            res = await run.io_bound(processar, p["id"], img, dict(state["params"]))
        except ValueError as erro:      # processo incompatível com o tipo da imagem
            ui.notify(str(erro), type="warning")
            return
        except Exception as erro:       # qualquer outro problema
            ui.notify(f"Erro ao processar: {erro}", type="negative")
            return
        finally:
            btn_aplicar.props(remove="loading")
        state["saida"] = res["saida"]
        saida_wrap.set_visibility(True)
        saida_vazio.set_visibility(False)
        saida_titulo.set_text(p.get("saida_titulo", "Imagem de saída"))
        # a barra de varredura é disparada pelo JavaScript quando a imagem termina de desenhar
        desenhar(saida_canvas, saida_leitura, res["saida"], caixa=saida_wrap)
        extras_box.clear()
        with extras_box:
            for titulo, im in res["extras"]:
                with ui.element("section").classes("painel"):
                    ui.label(titulo).classes("painel-titulo")
                    with ui.element("div").classes("palco"):
                        canvas = ui.element("canvas")
                    leitura = ui.label(DICA_LEITURA).classes("leitura")
                desenhar(canvas, leitura, im)
        extras_card.set_visibility(bool(res["extras"]))
        btn_salvar.set_enabled(True)
        btn_continuar.set_enabled(True)
        construir_comparativo(img, res["saida"])

    def construir_comparativo(antes: Image.Image, depois: Image.Image):
        comp_box.clear()
        with comp_box:
            with ui.element("div").classes("duas"):
                for titulo, im in (("antes", antes), ("depois", depois)):
                    with ui.element("section").classes("painel"):
                        ui.label(f"Histograma: {titulo}").classes("painel-titulo")
                        ui.echart(opcoes_histograma(im, animar=(titulo == "depois"))).style("height:340px")
            a, d = estatisticas(antes), estatisticas(depois)
            nomes = ("Mínimo", "Máximo", "Média", "Desvio padrão")
            casas = (0, 0, 1, 1)
            linhas = [{"metrica": n, "antes": f"{x:.{c}f}", "depois": f"{y:.{c}f}"}
                      for n, x, y, c in zip(nomes, a, d, casas)]
            with ui.element("section").classes("painel"):
                ui.table(columns=[
                    {"name": "metrica", "label": "Brilho (tons de cinza)", "field": "metrica", "align": "left"},
                    {"name": "antes", "label": "Antes", "field": "antes", "align": "right"},
                    {"name": "depois", "label": "Depois", "field": "depois", "align": "right"},
                ], rows=linhas, row_key="metrica").props("flat dense").classes("w-full")
        comp_card.set_visibility(True)

    def salvar():
        im = state["saida"]
        if im is None:
            return
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        partes = [Path(state["nome"]).stem] + [pid for pid, _ in state["etapas"]] + [state["proc"]["id"]]
        nome = "_".join(partes) + ".png"
        ui.download(buf.getvalue(), nome)

    def mostrar(tela: str):
        envio_box.set_visibility(tela == "envio")
        trabalho_box.set_visibility(tela == "trabalho")

    def desenhar(canvas, leitura, img: Image.Image, caixa=None):
        """Manda a imagem para o navegador desenhar em um <canvas>, com a leitura do pixel."""
        ui.run_javascript(
            f"labDesenhar({canvas.id}, {leitura.id}, {json.dumps(img_uri(img, MAX_EXIBICAO))}, "
            f"{json.dumps(img.mode)}, {caixa.id if caixa is not None else 'null'})")

    def definir_entrada(img: Image.Image):
        """Troca a imagem de entrada: nova imagem, resultado reaproveitado ou desfazer."""
        state["img"] = img
        desenhar(original_canvas, original_leitura, img)
        info_nome.set_text(state["nome"])
        info_dim.set_text(f"{img.width} × {img.height} px")
        info_tipo.set_text("Escala de cinza, 8 bits" if img.mode == "L" else "Colorida, RGB 24 bits")
        info_etapas.set_text("Etapas: " + " → ".join(["Original"] + [nome for _, nome in state["etapas"]]))
        btn_desfazer.set_enabled(bool(state["historico"]))
        limpar_saida()
        atualizar_disponibilidade()

    def carregar(img: Image.Image, nome: str, aviso_conv: str | None = None):
        state.update(nome=nome, historico=[], etapas=[])
        definir_entrada(img)
        mostrar("trabalho")
        if aviso_conv:
            ui.notify(aviso_conv, type="info")

    def usar_resultado():
        """Aproveita a imagem de saída como nova entrada, para aplicar outro processo em cima dela."""
        p, nova = state["proc"], state["saida"]
        if p is None or nova is None:
            return
        state["historico"].append({"img": state["img"], "etapas": list(state["etapas"])})
        state["etapas"].append((p["id"], p["nome"]))
        definir_entrada(nova)
        ui.notify("O resultado virou a nova entrada. Escolha o próximo processo.", type="positive")

    def desfazer():
        """Volta para a imagem de entrada da etapa anterior."""
        if not state["historico"]:
            return
        anterior = state["historico"].pop()
        state["etapas"] = anterior["etapas"]
        definir_entrada(anterior["img"])

    async def ao_enviar(e):
        dados, nome = await ler_upload(e)
        uploader.reset()
        try:
            img = Image.open(io.BytesIO(dados))
            img.load()
        except Exception:
            ui.notify("Não consegui abrir esse arquivo. Envie uma imagem PNG.", type="negative")
            return
        img, conv = normalizar(img)
        carregar(img, nome, conv)

    # ---------- topo ----------
    with ui.element("header").classes("hero w-full"):
        with ui.element("div").classes("wrap"):
            ui.label(NOME_PROJETO).classes("lab-title")
            sub_nome = ui.label().classes("lab-sub-name")
            sub_nome.set_visibility(False)
            subtitulo = ui.label(SUBTITULO_PADRAO).classes("lab-sub")
            tech = ui.expansion("Nos bastidores: como isso foi programado", icon="code").classes("tech w-full")
            with tech:
                tech_formula = ui.label().classes("tech-formula w-full")
                tech_texto = ui.label().classes("tech-texto")
            tech.set_visibility(False)

    with ui.element("main").classes("wrap").style("padding-top:28px;padding-bottom:56px"):
        # ---------- tela 1: enviar imagem ----------
        envio_box = ui.element("div").classes("w-full").style("display:flex;flex-direction:column;gap:28px;max-width:960px;margin:0 auto")
        with envio_box:
            uploader = ui.upload(on_upload=ao_enviar, auto_upload=True, multiple=False,
                                 on_rejected=lambda: ui.notify("Esse arquivo não parece ser uma imagem.", type="warning"),
                                 ).props('accept="image/*"').style(
                "position:absolute;width:1px;height:1px;opacity:0;overflow:hidden;pointer-events:none")
            ui.add_body_html(f"<script>window.labUploadId = {uploader.id};</script>")

            dropzone = ui.element("div").classes("dropzone").props("tabindex=0 role=button")
            dropzone.on("click", js_handler=f"() => getElement({uploader.id}).$refs.qRef.pickFiles()")
            with dropzone:
                ui.icon("add_photo_alternate").classes("text-6xl").style("color:var(--mag)")
                ui.label("Arraste uma imagem para cá").classes("dz-titulo")
                ui.label("Ou cole com Ctrl+V. Ou escolha um arquivo do computador (PNG).").classes("muted")
                ui.button("Escolher arquivo", icon="folder_open").props("unelevated no-caps color=primary").classes("mt-3")

            ui.label("Ou teste com uma imagem de exemplo").classes("sec-titulo")
            with ui.element("div").style("display:flex;flex-wrap:wrap;gap:18px;justify-content:center"):
                for i, (nome, desc, _) in enumerate(AMOSTRAS):
                    exemplo = _amostra_cache(i)
                    card = ui.element("div").classes("amostra").props("tabindex=0 role=button")
                    with card:
                        ui.image(img_uri(exemplo, 360)).classes("w-full")
                        ui.label(nome).classes("amostra-nome")
                        ui.label(desc).classes("amostra-desc")
                    card.on("click", lambda n=nome, im=exemplo: carregar(im.copy(), f"{n}.png"))
                    card.on("keydown.enter", lambda n=nome, im=exemplo: carregar(im.copy(), f"{n}.png"))

        # ---------- tela 2: processar ----------
        trabalho_box = ui.element("div").classes("work")
        with trabalho_box:
            # menu lateral de processos
            with ui.element("nav").classes("rail"):
                ui.label("Processos").classes("rail-titulo")
                for cat in CATEGORIAS:
                    cabeca = ui.element("div").classes("cat-head").props("tabindex=0 role=button")
                    with cabeca:
                        ui.icon(cat["icon"]).classes("text-xl")
                        ui.label(cat["nome"]).classes("grow")
                        seta = ui.icon("expand_less" if cat["aberta"] else "expand_more")
                        ui.tooltip(cat["dica"]).props(TIP)
                    corpo = ui.element("div").classes("w-full")
                    with corpo:
                        for p in [q for q in PROCESSOS if q["cat"] == cat["id"]]:
                            item = ui.element("div").classes("proc").props("tabindex=0 role=button")
                            with item:
                                ui.label(p["nome"])
                                dicas[p["id"]] = ui.tooltip(p["dica"]).props(TIP)
                            item.on("click", lambda p=p: selecionar(p))
                            item.on("keydown.enter", lambda p=p: selecionar(p))
                            itens[p["id"]] = item
                    corpo.set_visibility(cat["aberta"])

                    def alternar(c=corpo, s=seta):
                        c.set_visibility(not c.visible)
                        s.set_name("expand_less" if c.visible else "expand_more")

                    cabeca.on("click", alternar)
                    cabeca.on("keydown.enter", alternar)

            # coluna principal
            with ui.element("div").classes("main"):
                with ui.element("div").classes("infobar"):
                    ui.icon("image").classes("text-xl")
                    info_nome = ui.label().classes("font-bold")
                    info_dim = ui.label().classes("muted")
                    info_tipo = ui.badge().props("color=secondary")
                    info_etapas = ui.label().classes("muted")
                    ui.space()
                    btn_desfazer = ui.button("Desfazer etapa", icon="undo", on_click=desfazer).props(
                        "flat no-caps color=primary")
                    btn_desfazer.set_enabled(False)
                    ui.button("Trocar imagem", icon="swap_horiz", on_click=lambda: mostrar("envio")).props(
                        "flat no-caps color=primary")

                with ui.element("div").classes("duas"):
                    with ui.element("section").classes("painel"):
                        ui.label("Imagem de entrada").classes("painel-titulo")
                        with ui.element("div").classes("palco"):
                            original_canvas = ui.element("canvas")
                        original_leitura = ui.label(DICA_LEITURA).classes("leitura")
                    with ui.element("section").classes("painel"):
                        saida_titulo = ui.label("Imagem de saída").classes("painel-titulo")
                        with ui.element("div").classes("palco"):
                            saida_vazio = ui.label(
                                "O resultado aparece aqui depois que você escolher um processo e clicar em Aplicar."
                            ).classes("palco-vazio")
                            saida_wrap = ui.element("div").classes("rv-wrap")
                            with saida_wrap:
                                saida_canvas = ui.element("canvas").classes("rv-img")
                                ui.element("div").classes("scan")
                            saida_wrap.set_visibility(False)
                        saida_leitura = ui.label(DICA_LEITURA).classes("leitura")

                with ui.element("section").classes("painel"):
                    painel_titulo = ui.label("Parâmetros").classes("painel-titulo")
                    vazio_params = ui.label(
                        "Escolha um processo na lista ao lado para ajustar os parâmetros."
                    ).classes("muted")
                    params_box = ui.element("div").classes("params")
                    acoes = ui.element("div").style("display:flex;gap:12px;flex-wrap:wrap;margin-top:18px")
                    with acoes:
                        btn_aplicar = ui.button("Aplicar", icon="play_arrow", on_click=aplicar).props("unelevated no-caps color=primary")
                        btn_salvar = ui.button("Salvar resultado (.png)", icon="download", on_click=salvar).props(
                            "outline no-caps color=secondary")
                        btn_continuar = ui.button("Usar resultado como nova entrada", icon="redo",
                                                  on_click=usar_resultado).props("outline no-caps color=primary")
                    acoes.set_visibility(False)
                    btn_salvar.set_enabled(False)
                    btn_continuar.set_enabled(False)

                extras_card = ui.element("section").classes("secao")
                with extras_card:
                    ui.label("Dados e imagens acessórias").classes("secao-titulo")
                    extras_box = ui.element("div").classes("duas")
                extras_card.set_visibility(False)

                comp_card = ui.element("section").classes("secao")
                with comp_card:
                    ui.label("Comparativo antes e depois").classes("secao-titulo")
                    ui.label("Eixo horizontal: intensidade (0 a 255). "
                             "Eixo vertical: quantidade de pixels com aquela intensidade.").classes("muted")
                    comp_box = ui.element("div").classes("secao").style("gap:20px")
                comp_card.set_visibility(False)

        trabalho_box.set_visibility(False)


if __name__ in {"__main__", "__mp_main__"}:
    ui.run(title=NOME_PROJETO, dark=False, favicon="🔬", reload=False)