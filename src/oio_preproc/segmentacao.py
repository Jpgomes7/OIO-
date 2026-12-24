"""Segmentação de disco óptico e escavação: U-Net leve (encoder MobileNetV2) para a ROI de 2,5 DD, entrada 224 px."""
from __future__ import annotations

import numpy as np


def unet(lado: int = 224, alpha: float = 0.35):
    """Encoder MobileNetV2 pré-treinado com BatchNorm em modo de inferência: com poucas imagens, as
    estatísticas móveis do BN não acompanham o ajuste fino e a validação diverge desde a 1ª época.
    No decodificador, o BN usa momento 0,9 (e não 0,99): com ~20 lotes por época, as médias móveis do padrão
    levam dezenas de épocas para alcançar as do treino e a validação fica presa perto de zero nesse meio-tempo."""
    import tensorflow as tf
    L = tf.keras.layers
    base = tf.keras.applications.MobileNetV2(input_shape=(lado, lado, 3), include_top=False, alpha=alpha,
                                             weights="imagenet")
    nomes = ["block_1_expand_relu", "block_3_expand_relu", "block_6_expand_relu", "block_13_expand_relu",
             "block_16_project"]
    enc = tf.keras.Model(base.input, [base.get_layer(n).output for n in nomes])
    ent = tf.keras.Input((lado, lado, 3))
    s = enc(L.Rescaling(1 / 127.5, offset=-1)(ent), training=False)
    x = s[-1]
    for pulo, f in zip(reversed(s[:-1]), (192, 96, 48, 32)):
        x = L.Conv2DTranspose(f, 3, strides=2, padding="same")(x)
        x = L.Concatenate()([x, pulo])
        x = L.Activation("relu")(L.BatchNormalization(momentum=0.9)(L.SeparableConv2D(f, 3, padding="same", use_bias=False)(x)))
    x = L.Conv2DTranspose(16, 3, strides=2, padding="same", activation="relu")(x)
    return tf.keras.Model(ent, L.Conv2D(2, 1, activation="sigmoid", dtype="float32")(x))


def _dice_suave(y, p, canal=None):
    import tensorflow as tf
    if canal is not None:
        y, p = y[..., canal:canal + 1], p[..., canal:canal + 1]
    return tf.reduce_mean((2 * tf.reduce_sum(y * p, (1, 2)) + 1) / (tf.reduce_sum(y + p, (1, 2)) + 1))


def perda(y, p):
    import tensorflow as tf
    return 1 - _dice_suave(y, p) + tf.reduce_mean(tf.keras.losses.binary_crossentropy(y, p))


def dice_disco(y, p):
    return _dice_suave(y, p, 0)


def dice_escavacao(y, p):
    return _dice_suave(y, p, 1)


def _aumentar(x, y):
    import tensorflow as tf
    xy = tf.concat([x, y * 255.0], -1)
    xy = tf.image.random_flip_left_right(xy)
    xy = tf.image.random_flip_up_down(xy)
    x, y = xy[..., :3], xy[..., 3:] / 255.0
    x = tf.clip_by_value(tf.image.random_contrast(tf.image.random_brightness(x, 25.0), 0.8, 1.2), 0, 255)
    return x, y


def treinar(X: np.ndarray, Y: np.ndarray, itr: np.ndarray, iva: np.ndarray, epocas: int = 60, lote: int = 16,
            taxa: float = 3e-4, paciencia: int = 12, inicio_parada: int = 15, verbose: int = 2):
    """Treina a U-Net em X[itr] e escolhe os pesos pelo Dice de validação em X[iva] (nunca no teste).
    A parada antecipada só passa a valer depois de `inicio_parada` épocas, quando o BN do decodificador já se
    estabilizou; antes disso a validação oscila e a parada cortava o treino cedo demais. Retorna (modelo, histórico)."""
    import tensorflow as tf
    modelo = unet(X.shape[1])
    modelo.compile(tf.keras.optimizers.Adam(taxa), loss=perda, metrics=[dice_disco, dice_escavacao])
    ds = (tf.data.Dataset.from_tensor_slices((X[itr].astype(np.float32), Y[itr].astype(np.float32)))
          .shuffle(len(itr)).map(_aumentar, num_parallel_calls=tf.data.AUTOTUNE).batch(lote)
          .prefetch(tf.data.AUTOTUNE))
    cb = [tf.keras.callbacks.EarlyStopping("val_dice_escavacao", mode="max", patience=paciencia,
                                           restore_best_weights=True, start_from_epoch=inicio_parada),
          tf.keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.5, patience=5, min_lr=1e-5)]
    hist = modelo.fit(ds, validation_data=(X[iva].astype(np.float32), Y[iva].astype(np.float32)),
                      epochs=epocas, verbose=verbose, callbacks=cb)
    return modelo, hist


def limpar_mascaras(prob: np.ndarray, limiar: float = 0.5) -> np.ndarray:
    """Probabilidades (H, W, 2) → máscaras binárias: maior componente do disco; escavação restrita ao disco."""
    from .padronizacao import maior_componente
    p = prob > limiar
    disco = maior_componente(p[..., 0].astype(np.uint8)) > 0 if p[..., 0].any() else p[..., 0]
    esc = p[..., 1] & disco
    if esc.any():
        esc = maior_componente(esc.astype(np.uint8)) > 0
    return np.stack([disco, esc], -1)


def prever(modelo, X: np.ndarray, limiar: float = 0.5) -> np.ndarray:
    """Máscaras binárias (N, H, W, 2): maior componente do disco; escavação restrita ao disco."""
    return np.stack([limpar_mascaras(p, limiar) for p in modelo.predict(X.astype(np.float32), verbose=0)])


def escavacao_valida(disco: np.ndarray, escavacao: np.ndarray) -> bool:
    """False quando a máscara de escavação está vazia ou fora do disco, ou seja, não é uma anotação. Guarda contra erro
    de extração: até 23/12/2026, 92 das 488 máscaras do PAPILA eram a borda da figura (ver `download_data._area_do_grafico`)."""
    e = escavacao > 0
    return bool(e.any() and (e & (disco > 0)).sum() > 0.5 * e.sum())


def dice(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a > 0, b > 0
    return float(2 * (a & b).sum() / max(1, a.sum() + b.sum()))
