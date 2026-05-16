import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from tensorflow import keras


PASTA_PROJETO = Path(__file__).resolve().parent
CAMINHO_MODELO = PASTA_PROJETO / "modelo_mnist.keras"
PASTA_IMAGENS = PASTA_PROJETO / "imagens"
EXTENSOES_IMAGEM = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def carregar_e_preprocessar_imagem(caminho_imagem):
    """Prepara uma imagem externa para ficar parecida com o formato do MNIST."""
    imagem = Image.open(caminho_imagem)

    # Converte para escala de cinza, pois o MNIST nao usa imagens coloridas.
    imagem = imagem.convert("L")

    # Redimensiona para 28x28 pixels, o mesmo tamanho usado no treinamento.
    # LANCZOS preserva melhor a qualidade visual no redimensionamento.
    imagem = ImageOps.fit(imagem, (28, 28), method=Image.Resampling.LANCZOS)

    pixels = np.array(imagem).astype("float32")

    # O MNIST usa fundo escuro e numero claro. Se a imagem tiver fundo claro
    # com numero escuro, invertemos as cores automaticamente.
    bordas = np.concatenate(
        [
            pixels[0, :],
            pixels[-1, :],
            pixels[:, 0],
            pixels[:, -1],
        ]
    )
    if bordas.mean() > 127:
        pixels = 255.0 - pixels

    # Normaliza de 0-255 para 0-1, como no treinamento.
    pixels = pixels / 255.0

    # Ajusta para o formato esperado pelo modelo: 1 imagem, 28 altura,
    # 28 largura e 1 canal de cor.
    pixels = pixels.reshape(1, 28, 28, 1)

    return pixels


def resolver_caminho_imagem(nome_ou_caminho):
    """Aceita tanto 'numero_2.png' quanto 'imagens/numero_2.png'."""
    caminho = Path(nome_ou_caminho)

    if caminho.exists():
        return caminho

    caminho_relativo_ao_projeto = PASTA_PROJETO / caminho
    if caminho_relativo_ao_projeto.exists():
        return caminho_relativo_ao_projeto

    caminho_na_pasta = PASTA_IMAGENS / nome_ou_caminho
    if caminho_na_pasta.exists():
        return caminho_na_pasta

    raise FileNotFoundError(
        f"Imagem nao encontrada. Verifique se o arquivo existe em: {PASTA_IMAGENS}"
    )


def carregar_modelo():
    if not CAMINHO_MODELO.exists():
        raise FileNotFoundError(
            "Modelo nao encontrado. Execute primeiro: python treinar_modelo.py"
        )

    return keras.models.load_model(CAMINHO_MODELO)


def prever_com_modelo(modelo, caminho_imagem):
    imagem_preparada = carregar_e_preprocessar_imagem(caminho_imagem)

    probabilidades = modelo.predict(imagem_preparada, verbose=0)[0]
    numero_previsto = int(np.argmax(probabilidades))
    confianca = float(probabilidades[numero_previsto]) * 100

    return numero_previsto, confianca


def prever(caminho_imagem):
    modelo = carregar_modelo()
    return prever_com_modelo(modelo, caminho_imagem)


def listar_imagens_da_pasta():
    """Lista todos os arquivos de imagem suportados dentro da pasta imagens."""
    return sorted(
        arquivo
        for arquivo in PASTA_IMAGENS.iterdir()
        if arquivo.is_file() and arquivo.suffix.lower() in EXTENSOES_IMAGEM
    )


def prever_todas_as_imagens():
    """Carrega o modelo uma unica vez e testa todas as imagens da pasta."""
    imagens = listar_imagens_da_pasta()

    if not imagens:
        print(f"Nenhuma imagem encontrada em: {PASTA_IMAGENS}")
        return

    modelo = carregar_modelo()

    print(f"Testando {len(imagens)} imagem(ns) da pasta: {PASTA_IMAGENS}\n")

    for caminho_imagem in imagens:
        numero, confianca = prever_com_modelo(modelo, caminho_imagem)
        print(f"{caminho_imagem.name:<25} -> numero {numero} | confianca {confianca:.2f}%")


def main():
    parser = argparse.ArgumentParser(
        description="Preve qual digito aparece em uma imagem usando o modelo MNIST."
    )
    parser.add_argument(
        "imagem",
        nargs="?",
        help="Nome da imagem dentro da pasta imagens ou caminho completo do arquivo.",
    )
    parser.add_argument(
        "--todos",
        action="store_true",
        help="Testa todas as imagens da pasta imagens.",
    )
    args = parser.parse_args()

    if args.todos:
        prever_todas_as_imagens()
        return

    if not args.imagem:
        parser.error("informe uma imagem ou use --todos")

    caminho_imagem = resolver_caminho_imagem(args.imagem)
    numero, confianca = prever(caminho_imagem)

    print(f"Imagem analisada: {caminho_imagem}")
    print(f"Numero previsto: {numero}")
    print(f"Confianca: {confianca:.2f}%")


if __name__ == "__main__":
    main()
