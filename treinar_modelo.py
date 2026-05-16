from pathlib import Path

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# Caminho onde o modelo treinado sera salvo.
CAMINHO_MODELO = Path(__file__).with_name("modelo_mnist.keras")


def carregar_e_preparar_dados():
    """Carrega o MNIST e deixa as imagens no formato esperado pela CNN."""
    (x_treino, y_treino), (x_teste, y_teste) = keras.datasets.mnist.load_data()

    # O MNIST vem com pixels de 0 a 255. Dividimos por 255 para normalizar
    # tudo para a faixa de 0 a 1, o que ajuda a rede neural a aprender melhor.
    x_treino = x_treino.astype("float32") / 255.0
    x_teste = x_teste.astype("float32") / 255.0

    # Uma CNN espera uma dimensao de canal. Como as imagens sao em escala de
    # cinza, existe apenas 1 canal: 28x28x1.
    x_treino = x_treino.reshape(-1, 28, 28, 1)
    x_teste = x_teste.reshape(-1, 28, 28, 1)

    return (x_treino, y_treino), (x_teste, y_teste)


def criar_modelo():
    """Cria uma rede neural convolucional simples para classificar 0 a 9."""
    modelo = keras.Sequential(
        [
            keras.Input(shape=(28, 28, 1)),

            # Camadas convolucionais extraem padroes visuais, como bordas e curvas.
            layers.Conv2D(32, kernel_size=(3, 3), activation="relu"),
            layers.MaxPooling2D(pool_size=(2, 2)),

            layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
            layers.MaxPooling2D(pool_size=(2, 2)),

            # Flatten transforma os mapas 2D em um vetor para a parte densa.
            layers.Flatten(),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.3),

            # A saida tem 10 neuronios, um para cada classe: digitos 0 a 9.
            layers.Dense(10, activation="softmax"),
        ]
    )

    modelo.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return modelo


def main():
    (x_treino, y_treino), (x_teste, y_teste) = carregar_e_preparar_dados()
    modelo = criar_modelo()

    print("Resumo do modelo:")
    modelo.summary()

    print("\nIniciando treinamento...")
    modelo.fit(
        x_treino,
        y_treino,
        epochs=5,
        batch_size=128,
        validation_split=0.1,
    )

    print("\nAvaliando nos dados de teste...")
    perda, acuracia = modelo.evaluate(x_teste, y_teste, verbose=0)
    print(f"Perda no teste: {perda:.4f}")
    print(f"Acuracia no teste: {acuracia * 100:.2f}%")

    modelo.save(CAMINHO_MODELO)
    print(f"\nModelo salvo em: {CAMINHO_MODELO}")


if __name__ == "__main__":
    # Deixa a saida do TensorFlow um pouco mais limpa no terminal.
    tf.get_logger().setLevel("ERROR")
    main()
