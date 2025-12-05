"""
optimizer.py

Implementación de optimizadores clásicos utilizados en el entrenamiento de redes neuronales.

Incluye:
- SGD (Descenso del gradiente)
- Momentum
- Adagrad
- RMSprop
- Adam

Cada optimizador actualiza los pesos `in-place`, y puede manejar múltiples tensores de pesos independientes gracias a identificadores únicos.
"""

import cupy as cp


class Optimizer:
    """
    Clase base para optimizadores.

    Define la interfaz estándar que deben implementar todas las subclases.
    """
    def update(self, parameter_name, parameter, d_parameter):
        raise NotImplementedError("Este método debe ser implementado por la subclase.")
    
class SGD(Optimizer):
    """
    Descenso del Gradiente Estocástico (SGD).

    Actualiza los pesos utilizando únicamente el gradiente y la tasa de aprendizaje.

    Args:
        learning_rate (float): Tasa de aprendizaje.
        weight_decay (float): L2 regularization (typically 0.001)
    """

    def __init__(self, learning_rate, weight_decay=0):
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay

    def update(self, parameter_name, parameter, d_parameter):
        # L2 regularization solo lo aplicamos sobre los pesos, no sobre bias, gamma o beta.
        if parameter_name == "weights" and self.weight_decay > 0:
            d_parameter += self.weight_decay * parameter 

        parameter[:] = parameter - self.learning_rate * d_parameter
    
class Momentum(Optimizer):
    """
    Descenso del Gradiente con Momentum.

    Usa una velocidad acumulada que actúa como memoria del gradiente anterior,
    lo que permite suavizar las actualizaciones y acelerar el descenso.

    Args:
        learning_rate (float): Tasa de aprendizaje.
        momentum (float): Factor de momentum (valor típico = 0.9).
        weight_decay (float): L2 regularization (typically 0.001)
    """

    def __init__(self, learning_rate, momentum, weight_decay=0):
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.weight_decay = weight_decay

        self.velocity = {}

    def update(self, parameter_name, parameter, d_parameter):
        parameter_id = id(parameter)

        # Inicializa la velocidad si es la primera vez para este parametro
        if parameter_id not in self.velocity:
            self.velocity[parameter_id] = cp.zeros_like(parameter)

        # L2 regularization solo lo aplicamos sobre los pesos, no sobre bias, gamma o beta.
        if parameter_name == "weights" and self.weight_decay > 0:
            d_parameter += self.weight_decay * parameter 

        self.velocity[parameter_id] = self.momentum * self.velocity[parameter_id] + self.learning_rate * d_parameter
        parameter[:] = parameter - self.velocity[parameter_id]

class Adagrad(Optimizer):
    """
    Adagrad adapta la tasa de aprendizaje a cada parámetro de forma individual.

    Acumula el cuadrado de los gradientes para ajustar automáticamente el paso
    de cada parámetro: más grande para parámetros poco actualizados, más pequeño para parámetros con gradientes grandes.

    Args:
        learning_rate (float): Tasa de aprendizaje.
        weight_decay (float): L2 regularization (typically 0.001)
    """

    def __init__(self, learning_rate, weight_decay=0):
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.eps = 1e-8

        self.G = {}

    def update(self, parameter_name, parameter, d_parameter):
        parameter_id = id(parameter)

        # Inicializa G si es la primera vez para este parametro
        if parameter_id not in self.G:
            self.G[parameter_id] = cp.zeros_like(parameter)

        # L2 regularization solo lo aplicamos sobre los pesos, no sobre bias, gamma o beta.
        if parameter_name == "weights" and self.weight_decay > 0:
            d_parameter += self.weight_decay * parameter

        self.G[parameter_id] = self.G[parameter_id] + d_parameter ** 2

        parameter[:] = parameter - self.learning_rate * d_parameter / cp.sqrt(self.G[parameter_id] + self.eps)
    
class RMSprop(Optimizer):
    """
    RMSprop: optimizador adaptativo que usa una media móvil del cuadrado del gradiente.

    Similar a Adagrad pero con decaimiento exponencial del historial de gradientes,
    lo que permite un entrenamiento más estable a largo plazo.

    Args:
        learning_rate (float): Tasa de aprendizaje.
        rho (float): Factor de decaimiento (valor típico = 0.9).
        weight_decay (float): L2 regularization (typically 0.001)
    """

    def __init__(self, learning_rate, rho, weight_decay=0):
        self.learning_rate = learning_rate
        self.rho = rho
        self.weight_decay = weight_decay
        self.eps = 1e-8

        self.Eg2 = {}

    def update(self, parameter_name, parameter, d_parameter):
        parameter_id = id(parameter)

        # Inicializa Eg2 si es la primera vez para estos pesos
        if parameter_id not in self.Eg2:
            self.Eg2[parameter_id] = cp.zeros_like(parameter)

        # L2 regularization solo lo aplicamos sobre los pesos, no sobre bias, gamma o beta.
        if parameter_name == "weights" and self.weight_decay > 0:
            d_parameter += self.weight_decay * parameter

        self.Eg2[parameter_id] = self.rho * self.Eg2[parameter_id] + (1 - self.rho) * d_parameter ** 2

        parameter[:] = parameter - self.learning_rate * d_parameter / cp.sqrt(self.Eg2[parameter_id] + self.eps)

class Adam(Optimizer):
    """
    Adam optimizer (Adaptive Moment Estimation).
    Combines Momentum and RMSprop by adapting the learning rate.

    Args:
        learning_rate (float): Step size for weight updates
        beta1 (float): Exponential decay rate for the first moment estimate (typically 0.9)
        beta2 (float): Exponential decay rate for the second moment estimate (typically 0.999)
        weight_decay (float): L2 regularization (typically 0.001)
    """
    def __init__(self, learning_rate, beta1, beta2, weight_decay=0):
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.weight_decay = weight_decay
        self.eps = 1e-8

        # Per-weight tracking
        self.t = {}  # time step
        self.m = {}  # first moment estimate (mean of gradients)
        self.v = {}  # second moment estimate (variance of gradients)

        assert 0 <= self.beta1 < 1
        assert 0 <= self.beta2 < 1
        assert self.learning_rate > 0


    def update(self, parameter_name, parameter, d_parameter):
        """
        Performs the Adam update on the given parameter.

        Args:
            parameter_name (str): Obtenemos el nombre para poder discriminar en L2 regularization.
            parameter (cp.ndarray): Current parameter to update
            d_parameter (cp.ndarray): Gradient of the parameter
        """
        parameter_id = id(parameter)

        # Initialize moments if this is the first update for these parameter
        if parameter_id not in self.m:
            self.m[parameter_id] = cp.zeros_like(parameter)
            self.v[parameter_id] = cp.zeros_like(parameter)
            self.t[parameter_id] = 0

        self.t[parameter_id] = self.t[parameter_id] + 1

        # L2 regularization solo lo aplicamos sobre los pesos, no sobre bias, gamma o beta.
        if parameter_name == "weights" and self.weight_decay > 0:
            d_parameter += self.weight_decay * parameter

        # Update biased first and second moments
        self.m[parameter_id] = self.beta1 * self.m[parameter_id] + (1 - self.beta1) * d_parameter
        self.v[parameter_id] = self.beta2 * self.v[parameter_id] + (1 - self.beta2) * (d_parameter ** 2)

        # Bias correction
        m_hat = self.m[parameter_id] / (1 - self.beta1 ** self.t[parameter_id])
        v_hat = self.v[parameter_id] / (1 - self.beta2 ** self.t[parameter_id])

        # Update parameter in-place
        parameter[:] = parameter - self.learning_rate * m_hat / cp.sqrt(v_hat + self.eps)



