"""
initializers.py

Contiene funciones y clases para la inicialización de pesos de capas densas
en redes neuronales. Se implementan los métodos más comunes como Xavier, He y LeCun,
con soporte para distribuciones normal y uniforme.
"""

import cupy as cp
    
from enum import Enum


class InitMethods(Enum):
    """
    Enum que define los distintos métodos de inicialización de pesos disponibles.

    Los valores están basados en estrategias comunes como,
        He: ReLU, LeakyReLU, ...
        Xavier: Sigmoid, Tanh, Softmax, ...
        Lecun: ...
    Se utilizan para asegurar consistencia y prevenir errores de tipeo.
    """
    XAVIER_NORMAL = "xavier_normal"
    XAVIER_UNIFORM = "xavier_uniform"
    HE_NORMAL = "he_normal"
    HE_UNIFORM = "he_uniform"
    LECUN_NORMAL = "lecun_normal"
    LECUN_UNIFORM = "lecun_uniform"


def initialize_weights(shape: tuple[int, int], weights_initialization: InitMethods) -> cp.ndarray:
    """
    Inicializa pesos para una capa según el método especificado.

    Parameters
    ----------
    shape : tuple[int, int]
        Tupla (fan_in, fan_out) que define las dimensiones de la matriz de pesos.
    weights_initialization : InitMethods
        Método de inicialización a utilizar. Debe ser una instancia de InitMethods.

    Returns
    -------
    cp.ndarray
        Matriz de pesos inicializados con tipo float32.

    Raises
    ------
    ValueError
        Si el método de inicialización especificado no es reconocido.
    """
    fan_in, fan_out = shape

    if weights_initialization == InitMethods.XAVIER_NORMAL:
        return cp.random.randn(*shape).astype(cp.float32) * cp.sqrt(2.0 / (fan_in + fan_out))

    elif weights_initialization == InitMethods.XAVIER_UNIFORM:
        limit = cp.sqrt(6.0 / (fan_in + fan_out))
        return cp.random.uniform(-limit, limit, size=shape).astype(cp.float32)

    elif weights_initialization == InitMethods.HE_NORMAL:
        return cp.random.randn(*shape).astype(cp.float32) * cp.sqrt(2.0 / fan_in)

    elif weights_initialization == InitMethods.HE_UNIFORM:
        limit = cp.sqrt(6.0 / fan_in)
        return cp.random.uniform(-limit, limit, size=shape).astype(cp.float32)

    elif weights_initialization == InitMethods.LECUN_NORMAL:
        return cp.random.randn(*shape).astype(cp.float32) * cp.sqrt(1.0 / fan_in)

    elif weights_initialization == InitMethods.LECUN_UNIFORM:
        limit = cp.sqrt(3.0 / fan_in)
        return cp.random.uniform(-limit, limit, size=shape).astype(cp.float32)

    else:
        raise ValueError(f"Unknown initialization method: {weights_initialization}")
    
