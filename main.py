# Nome: Lucas de Oliveira Fratus
# RA: 134698

import argparse
from pathlib import Path

import numpy as np
from skimage import io, img_as_float, img_as_ubyte
from skimage.color import rgb2hsv, hsv2rgb


def validar_parametros(H, d):
    if not (0 <= H <= 360):
        raise ValueError("H deve estar entre 0 e 360.")

    if not (0 <= d <= 180):
        raise ValueError("d deve estar entre 0 e 180.")

    # Como 360 graus equivale a 0 graus
    if H == 360:
        H = 0

    return H, d


def calcular_mascara_matiz(h_deg, H, d):
    """
    Retorna uma máscara booleana indicando quais pixels possuem matiz
    dentro da faixa circular [H - d, H + d].

    h_deg: matriz com valores de matiz em graus, no intervalo [0, 360[
    H: matiz central, em graus
    d: distância angular, em graus
    """

    diferenca = ((h_deg - H + 180) % 360) - 180
    return np.abs(diferenca) <= d


def inverter_matiz(imagem_rgb, H, d):
    H, d = validar_parametros(H, d)

    # Converte RGB para HSV
    imagem_hsv = rgb2hsv(imagem_rgb)

    # Canal H vem normalizado em [0, 1[, então convertemos para graus
    h_deg = imagem_hsv[:, :, 0] * 360

    # Seleciona as matizes dentro da faixa desejada
    mascara = calcular_mascara_matiz(h_deg, H, d)

    # Aplica h - 180, usando módulo para manter no intervalo [0, 360[
    h_deg[mascara] = (h_deg[mascara] - 180) % 360

    # Volta o canal H para [0, 1[
    imagem_hsv[:, :, 0] = h_deg / 360

    # Converte HSV para RGB
    imagem_saida = hsv2rgb(imagem_hsv)

    return imagem_saida


def processar_imagem(caminho_entrada, caminho_saida, H, d):
    imagem = io.imread(caminho_entrada)

    if imagem.ndim != 3 or imagem.shape[2] < 3:
        raise ValueError("A imagem de entrada deve ser colorida RGB.")

    # Mantém apenas RGB caso a imagem tenha canal alfa
    imagem_rgb = imagem[:, :, :3]

    # Converte para float no intervalo [0, 1]
    imagem_rgb_float = img_as_float(imagem_rgb)

    imagem_processada = inverter_matiz(imagem_rgb_float, H, d)

    # Salva em formato uint8
    io.imsave(caminho_saida, img_as_ubyte(imagem_processada))


def main():
    parser = argparse.ArgumentParser(
        description="Inverte matizes de uma imagem RGB dentro da faixa [H-d, H+d]."
    )

    parser.add_argument("entrada", help="Caminho da imagem de entrada.")
    parser.add_argument("saida", help="Caminho da imagem de saída.")
    parser.add_argument("H", type=float, help="Matiz central, entre 0 e 360.")
    parser.add_argument("d", type=float, help="Distância angular, entre 0 e 180.")

    args = parser.parse_args()

    caminho_entrada = Path(args.entrada)
    caminho_saida = Path(args.saida)

    processar_imagem(caminho_entrada, caminho_saida, args.H, args.d)


if __name__ == "__main__":
    main()