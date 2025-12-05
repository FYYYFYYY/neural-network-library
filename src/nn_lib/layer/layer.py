"""
layer.py

Este módulo define distintas capas fundamentales utilizadas en redes neuronales
implementadas desde cero con NumPy.

Contiene:

- `Layer`: Clase base abstracta que define la interfaz común para todas las capas.
- `DenseLayer`: Capa totalmente conectada (fully connected).
- `DropoutLayer`: Capa de regularización mediante dropout (inverted dropout).
- `BatchNormalizationLayer`: Normalización por lotes (batch normalization).
- `LayerNormalizationLayer`: Normalización por capas (layer normalization).

Cada clase implementa los métodos `forward()` y `backward()`, y en su caso
`get_parameters()` para permitir el entrenamiento y la actualización de parámetros.
"""


import cupy as cp

from cupy.lib.stride_tricks import as_strided

from nn_lib.initializer.initializer import InitMethods, initialize_weights



class Layer:
    """
    Clase base abstracta para todas las capas de una red neuronal.

    Esta clase define la interfaz estándar que deben seguir todas las capas. 
    Cualquier subclase debe implementar los métodos `forward` y `backward`.

    Methods
    -------
    get_parameters():
        Devuelve los parámetros entrenables de la capa (si los hay).
    forward():
        Propagación hacia adelante. Debe ser implementado por subclases.
    backward():
        Propagación hacia atrás. Debe ser implementado por subclases.
    """

    # Nuevo método solo para guardar/cargar
    def get_params(self):
        return {}
    
    def get_grads(self):
        return {}

    def set_params(self, params):
        pass
    
    def forward(self):
        """
        Ejecuta la propagación hacia adelante de la capa.

        Raises
        ------
        NotImplementedError
            Si no es implementado en la subclase.
        """
        raise NotImplementedError("Not implemented")

    def backward(self):
        """
        Ejecuta la propagación hacia atrás de la capa.

        Raises
        ------
        NotImplementedError
            Si no es implementado en la subclase.
        """
        raise NotImplementedError("Not implemented")


class DenseLayer(Layer):
    def __init__(self, num_neurons: int, weights_initialization=InitMethods.HE_NORMAL):
        self.built = False

        self.num_neurons = num_neurons
        self.weights_initialization = weights_initialization

        self.weights = None
        self.bias = None
        self.d_weights = None
        self.d_bias = None

        self.inputs = None


    def build(self, inputs):
        self.weights = initialize_weights((inputs.shape[-1], self.num_neurons), self.weights_initialization)
        self.bias = cp.zeros((1, self.num_neurons), dtype=cp.float32)  # Iniciamos bias en ceros

        self.built = True
    
    # Todos los parametros que debemos guardar
    def get_params(self):
        return {"weights": self.weights, "bias": self.bias}
    
    # Todos los gradientes de los parametros que debemos actualizar con optimizer
    def get_grads(self):
        return {"weights": self.d_weights, "bias": self.d_bias}

    def set_params(self, params):
        self.weights = params["weights"]
        self.bias = params["bias"]

    def forward(self, inputs: cp.ndarray, **kwargs) -> cp.ndarray:
        if not self.built:
            self.build(inputs)

        self.inputs = inputs

        z = cp.dot(inputs, self.weights) + self.bias
        return z

    def backward(self, d_outputs: cp.ndarray) -> cp.ndarray:
        batch_size = d_outputs.shape[0]

        self.d_weights = cp.dot(self.inputs.T, d_outputs) / batch_size
        self.d_bias = cp.sum(d_outputs, axis=0, keepdims=True) / batch_size

        d_inputs = cp.dot(d_outputs, self.weights.T)
        return d_inputs


class DropoutLayer(Layer):
    """
    Capa de Dropout que implementa la regularización mediante inverted dropout.

    Durante el entrenamiento, esta capa apaga (pone a cero) aleatoriamente una fracción de las unidades 
    de entrada y escala las activaciones restantes. En la inferencia (modo evaluación), se comporta como 
    una función identidad.

    Atributes
    ---------
    dropout_rate : float
        Probabilidad de apagar una unidad.
    mask : cp.ndarray o None
        Máscara binaria utilizada durante el entrenamiento para aplicar el dropout y escalar las activaciones.
    """
        
    def __init__(self, dropout_rate: float):
        """
        Inicializa los parámetros de la capa de Dropout.

        Parameters
        ----------
        dropout_rate : float
            Fracción de unidades que se apagarán aleatoriamente. Debe estar en el rango (0, 1).
        """
        self.dropout_rate = dropout_rate
        self.mask = None

    def forward(self, inputs: cp.ndarray, training: bool = True) -> cp.ndarray:
        """
        Aplica el dropout a las entradas durante el entrenamiento.

        Parameters
        ----------
        inputs : cp.ndarray
            Datos de entrada con forma (batch_size, input_dim).
        training : bool
            Indica si la capa está en modo entrenamiento.

        Returns
        -------
        cp.ndarray
            Salida tras aplicar el dropout (si está en modo entrenamiento) o la entrada original (si está en evaluación).
        """
        if training:
            self.mask = (cp.random.rand(*inputs.shape) > self.dropout_rate).astype(cp.float32) / (1 - self.dropout_rate)
            return inputs * self.mask
        
        else:
            return inputs  # Passthrough
    
    def backward(self, d_outputs: cp.ndarray) -> cp.ndarray:
        """
        Propagación hacia atrás de la capa de dropout.

        Parameters
        ----------
        d_outputs : cp.ndarray
            Gradiente de la pérdida respecto a la salida de esta capa.

        Returns
        -------
        cp.ndarray
            Gradiente de la pérdida respecto a la entrada de esta capa.

        Raises
        ------
        RuntimeError
            Si se llama a `backward()` antes de haber ejecutado `forward()` en modo entrenamiento.
        """
        if self.mask is None:
            raise RuntimeError("DropoutLayer.backward() called before forward() in training mode.")
        
        return d_outputs * self.mask


class BatchNormalizationLayer(Layer):
    """
    Capa de normalización por lotes (Batch Normalization).

    Esta capa normaliza la activación de cada neurona del batch para tener media 0 y varianza 1,
    y luego aplica una transformación afín controlada por parámetros entrenables `gamma` y `beta`.

    Es útil para estabilizar y acelerar el entrenamiento de redes profundas.

    Attributes
    ----------
    eps : float
        Valor pequeño para evitar divisiones por cero al calcular la varianza.
    momentum : float
        Valor que controla la actualización exponencial de la media y varianza acumuladas.
    gamma : cp.ndarray
        Parámetro entrenable de escala.
    beta : cp.ndarray
        Parámetro entrenable de desplazamiento.
    d_gamma : cp.ndarray
        Gradiente de la pérdida con respecto a `gamma`.
    d_beta : cp.ndarray
        Gradiente de la pérdida con respecto a `beta`.
    mean : cp.ndarray
        Media del batch actual.
    variance : cp.ndarray
        Varianza del batch actual.
    std_inv : cp.ndarray
        Inverso de la desviación estándar.
    running_mean : cp.ndarray
        Media acumulada (para usar en evaluate).
    running_variance : cp.ndarray
        Varianza acumulada (para usar en evaluate).
    inputs_centered : cp.ndarray
        Entradas centradas (x - mean).
    inputs_hat : cp.ndarray
        Entradas normalizadas.
    """

    def __init__(self, momentum: float = 0.9):
        """
        Inicializa la capa de Batch Normalization.

        Parameters
        ----------
        momentum : float, optional
            Factor de actualización para las estadísticas acumuladas. Valor típico: 0.9.
        """
        self.built = False

        self.eps = 1e-5
        self.momentum = momentum

        self.gamma = None
        self.beta = None

        self.running_mean = None
        self.running_variance = None

        self.inputs_centered = None
        self.inputs_hat = None

        self.mean = None
        self.variance = None
        self.std_inv = None

    def build(self, inputs):
        input_size = inputs.shape[1:]
        self.gamma = cp.ones((1,) + input_size, dtype=cp.float32)
        self.beta = cp.zeros((1,) + input_size, dtype=cp.float32)
        self.running_mean = cp.zeros((1,) + input_size, dtype=cp.float32)
        self.running_variance = cp.zeros((1,) + input_size, dtype=cp.float32)

        self.built = True

    # Todos los parametros que debemos guardar
    def get_params(self):
        return {
            "gamma": self.gamma,
            "beta": self.beta,
            "running_mean": self.running_mean,
            "running_variance": self.running_variance
        }
    
    # Todos los gradientes de los parametros que debemos actualizar con optimizer
    def get_grads(self):
        return {"gamma": self.d_gamma, "beta": self.d_beta}

    def set_params(self, params):
        self.gamma = params["gamma"]
        self.beta = params["beta"]
        self.running_mean = params["running_mean"]
        self.running_variance = params["running_variance"]

    def forward(self, inputs: cp.ndarray, training: bool = True) -> cp.ndarray:
        """
        Propagación hacia adelante de la capa de Batch Normalization.

        Normaliza las entradas por batch durante el entrenamiento, y usa estadísticas acumuladas
        durante el evaluate.

        Parameters
        ----------
        inputs : cp.ndarray
            Entradas del batch actual, de forma (batch_size, input_size).
        training : bool
            Indica si la capa está en modo entrenamiento.

        Returns
        -------
        cp.ndarray
            Salida de la capa tras la normalización y transformación afín.
        """
        if not self.built:
            self.build(inputs)

        if training:
            self.mean = cp.mean(inputs, axis=0, keepdims=True)  # mean: shape (1, input_size)
            self.inputs_centered = inputs - self.mean
            self.variance = cp.mean((self.inputs_centered) ** 2, axis=0, keepdims=True)  # variance: shape (1, input_size)
            self.std_inv = 1 / cp.sqrt(self.variance + self.eps)

            self.inputs_hat = self.inputs_centered * self.std_inv

            # Actualización exponencial de medias y varianzas
            self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * self.mean
            self.running_variance = self.momentum * self.running_variance + (1 - self.momentum) * self.variance

        else:
            self.inputs_hat = (inputs - self.running_mean) / cp.sqrt(self.running_variance + self.eps)

        return self.gamma * self.inputs_hat + self.beta
    
    def backward(self, d_outputs: cp.ndarray) -> cp.ndarray:
        """
        Propagación hacia atrás de la capa de Batch Normalization.

        Calcula los gradientes con respecto a las entradas y los parámetros gamma y beta.

        Parameters
        ----------
        d_outputs : cp.ndarray
            Gradiente de la pérdida con respecto a la salida de esta capa.

        Returns
        -------
        cp.ndarray
            Gradiente de la pérdida con respecto a la entrada de la capa.
        """
        inv_batch_size = 1 / d_outputs.shape[0]

        # Gradientes con respecto a parámetros entrenables.
        self.d_gamma = cp.sum(d_outputs * self.inputs_hat, axis=0, keepdims=True)
        self.d_beta = cp.sum(d_outputs, axis=0, keepdims=True)
        
        d_inputs_hat = d_outputs * self.gamma

        sumatorio1 = cp.sum(d_inputs_hat, axis=0, keepdims=True)
        sumatorio2 = cp.sum(d_inputs_hat * self.inputs_centered, axis=0 ,keepdims=True)

        return (d_inputs_hat - sumatorio1 * inv_batch_size) * self.std_inv - self.inputs_centered * sumatorio2 * (self.std_inv ** 3) * inv_batch_size
    

class LayerNormalizationLayer(Layer):
    """
    Capa de normalización por capas (Layer Normalization).

    A diferencia de Batch Normalization, que normaliza por características a lo largo del batch, 
    Layer Normalization normaliza por característica dentro de cada muestra, lo que la hace especialmente 
    útil en modelos como RNNs o en tareas con batch size pequeño.

    Attributes
    ----------
    eps : float
        Valor pequeño para evitar división por cero en la normalización.
    gamma : cp.ndarray
        Parámetro entrenable de escala, con forma (1, input_size).
    beta : cp.ndarray
        Parámetro entrenable de desplazamiento, con forma (1, input_size).
    d_gamma : cp.ndarray
        Gradiente de la pérdida con respecto a `gamma`.
    d_beta : cp.ndarray
        Gradiente de la pérdida con respecto a `beta`.
    mean : cp.ndarray
        Media de cada muestra individual.
    variance : cp.ndarray
        Varianza de cada muestra individual.
    std_inv : cp.ndarray
        Inverso de la desviación estándar.
    inputs_centered : cp.ndarray
        Entradas centradas (x - mean).
    inputs_hat : cp.ndarray
        Entradas normalizadas.
    """

    def __init__(self):
        """
        Inicializa la capa de Layer Normalization.
        """
        self.built = False

        self.eps = 1e-5

        self.gamma = None
        self.beta = None

        self.inputs_centered = None
        self.inputs_hat = None

        self.mean = None
        self.variance = None
        self.std_inv = None

    def build(self, inputs):
        inputs_size = inputs.shape[-1]
        self.gamma = cp.ones((1, inputs_size), dtype=cp.float32)
        self.beta = cp.zeros((1, inputs_size), dtype=cp.float32)

        self.built = True

    # Todos los parametros que debemos guardar
    def get_params(self):
        return {"gamma": self.gamma, "beta": self.beta}
    
    # Todos los gradientes de los parametros que debemos actualizar con optimizer
    def get_grads(self):
        return {"gamma": self.d_gamma, "beta": self.d_beta}

    def set_params(self, params):
        self.gamma = params["gamma"]
        self.beta = params["beta"]

    def forward(self, inputs: cp.ndarray, **kwargs) -> cp.ndarray:
        """
        Propagación hacia adelante de la capa de Layer Normalization.

        Normaliza cada muestra individualmente para tener media 0 y varianza 1
        y aplica una transformación afín.

        Parameters
        ----------
        inputs : cp.ndarray
            Entradas de forma (batch_size, input_size).
        kwargs
            Esta capa ignora esta variable, implementada por consistencia con el resto.

        Returns
        -------
        cp.ndarray
            Salida normalizada y escalada de forma (batch_size, input_size).
        """
        if not self.built:
            self.build(inputs)

        self.mean = cp.mean(inputs, axis=1, keepdims=True)  # mean: shape (batch_size, 1)
        self.inputs_centered = inputs - self.mean
        self.variance = cp.mean((self.inputs_centered) ** 2, axis=1, keepdims=True)  # variance: shape (batch_size, 1)
        self.std_inv = 1 / cp.sqrt(self.variance + self.eps)

        self.inputs_hat = (self.inputs_centered) * self.std_inv

        return self.gamma * self.inputs_hat + self.beta
    
    def backward(self, d_outputs: cp.ndarray) -> cp.ndarray:
        """
        Propagación hacia atrás de la capa de Layer Normalization.

        Calcula los gradientes con respecto a las entradas y a los parámetros entrenables.

        Parameters
        ----------
        d_outputs : cp.ndarray
            Gradiente de la pérdida con respecto a la salida de la capa.

        Returns
        -------
        cp.ndarray
            Gradiente de la pérdida con respecto a la entrada de la capa.
        """
        inv_input_size = 1 / d_outputs.shape[1]

        # Gradientes con respecto a gamma y beta
        self.d_gamma = cp.sum(d_outputs * self.inputs_hat, axis=0, keepdims=True)
        self.d_beta = cp.sum(d_outputs, axis=0, keepdims=True)
        
        d_inputs_hat = d_outputs * self.gamma

        sumatorio1 = cp.sum(d_inputs_hat, axis=1, keepdims=True)
        sumatorio2 = cp.sum(d_inputs_hat * self.inputs_centered, axis=1 ,keepdims=True)

        return (d_inputs_hat - sumatorio1 * inv_input_size) * self.std_inv - self.inputs_centered * sumatorio2 * (self.std_inv ** 3) * inv_input_size
    

class ConvolutionalLayer(Layer):
    def __init__(self, num_filters: int, filter_dim: tuple, weights_initialization=InitMethods.HE_NORMAL, 
                 stride: tuple=(1,1), padding="valid"):
        # filter: (Fh, Fw)
        self.built = False

        self.padding = padding
        self.pixel_stride_h, self.pixel_stride_w = stride

        self.byte_stride_img = None
        self.byte_stride_depth = None
        self.byte_stride_h = None
        self.byte_stride_w = None

        self.num_filters = num_filters
        self.filter_h, self.filter_w = filter_dim

        self.weights_initialization = weights_initialization
 
        # Pesos: (filter.size, num_filters)
        self.weights = None
        self.bias = None

        self.d_weights = None
        self.d_bias = None

        # Tamaño de salida
        self.output_h = None
        self.output_w = None

        # Tamaño padding
        self.pad_top = None
        self.pad_bottom = None
        self.pad_left = None
        self.pad_right = None


    def compute_output_shape(self):
        if self.padding == "valid":
            self.output_h = (self.input_h - self.filter_h) // self.pixel_stride_h + 1
            self.output_w = (self.input_w - self.filter_w) // self.pixel_stride_w + 1

            self.pad_top = self.pad_bottom = 0
            self.pad_left = self.pad_right = 0

        elif self.padding == "same":
            self.output_h = int(cp.ceil(self.input_h / self.pixel_stride_h))
            self.output_w = int(cp.ceil(self.input_w / self.pixel_stride_w))

            pad_h_total = max((self.output_h - 1) * self.pixel_stride_h + self.filter_h - self.input_h, 0)
            pad_w_total = max((self.output_w - 1) * self.pixel_stride_w + self.filter_w - self.input_w, 0)

            self.pad_top = pad_h_total // 2
            self.pad_bottom = pad_h_total - self.pad_top
            self.pad_left = pad_w_total // 2
            self.pad_right = pad_w_total - self.pad_left
        
        else:
            raise ValueError(f"Not implemented: {self.padding}")
        
        assert self.input_h + self.pad_top + self.pad_bottom >= self.filter_h, "filter_h >= input_h + padding"
        assert self.input_w + self.pad_left + self.pad_right >= self.filter_w, "filter_w >= input_w + padding"

    def build(self, inputs):
        self.num_img, self.input_depth, self.input_h, self.input_w = inputs.shape
        self.byte_stride_img, self.byte_stride_depth, self.byte_stride_h, self.byte_stride_w = inputs.strides

        self.filter_size = self.input_depth * self.filter_h * self.filter_w 

        self.weights = initialize_weights((self.filter_size, self.num_filters), self.weights_initialization)
        self.bias = cp.zeros((1, self.num_filters), dtype=cp.float32)

        # compute output shape y pad
        self.compute_output_shape()

        self.built = True

    # Todos los parametros que debemos guardar
    def get_params(self):
        return {"weights": self.weights, "bias": self.bias}
    
    # Todos los gradientes de los parametros que debemos actualizar con optimizer
    def get_grads(self):
        return {"weights": self.d_weights, "bias": self.d_bias}

    def set_params(self, params):
        self.weights = params["weights"]
        self.bias = params["bias"]

    def im2col(self, inputs):
        # inputs: (num_img, C, img_h, img_w)
        # return: (batch_size, num_patches, filter_size)

        if self.padding == "valid":
            pass
            
        elif self.padding == "same":
            inputs = cp.pad(inputs, pad_width=((0, 0), (0, 0), (self.pad_top, self.pad_bottom), (self.pad_left, self.pad_right)),
                            mode="constant", constant_values=0)
            
            self.byte_stride_img, self.byte_stride_depth, self.byte_stride_h, self.byte_stride_w = inputs.strides
            
        else:
            raise ValueError(f"Not implemented: {self.padding}")


        output = as_strided(inputs, shape=(self.num_img, self.output_h, self.output_w, self.input_depth, self.filter_h, self.filter_w),
                        strides=(self.byte_stride_img, self.byte_stride_h * self.pixel_stride_h, self.byte_stride_w * self.pixel_stride_w,
                                  self.byte_stride_depth, self.byte_stride_h, self.byte_stride_w))

        self.inputs = output.reshape((self.num_img, -1, self.filter_size))

        return self.inputs

    def forward(self, inputs: cp.ndarray, **kwargs):
        if not self.built:
            self.build(inputs)

        self.num_img = inputs.shape[0]

        inputs = self.im2col(inputs)

        output = cp.dot(inputs, self.weights) + self.bias
        output = output.transpose(0, 2, 1)

        # return: (batch_size, num_filters, output_h, output_w)
        return output.reshape((-1, self.num_filters, self.output_h, self.output_w))
    
    def backward(self, d_outputs):
        d_outputs = d_outputs.reshape(-1, self.num_filters, self.output_h * self.output_w)

        self.d_weights = cp.einsum("bzx,bxy->yz", d_outputs, self.inputs) / self.num_img
        self.d_bias = cp.sum(d_outputs, axis=(0, 2)).reshape(1, self.num_filters) / self.num_img

        d_inputs = cp.zeros((self.num_img, self.input_depth,
                            self.input_h + self.pad_top + self.pad_bottom, self.input_w + self.pad_left + self.pad_right), dtype=cp.float32)

        d_inputs_patches = cp.dot(d_outputs.transpose(0, 2, 1), self.weights.T)

        patch_idx = 0
        for i in range(self.output_h):
            for j in range(self.output_w):
                h_start = i * self.pixel_stride_h
                w_start = j * self.pixel_stride_w
                patch = d_inputs_patches[:, patch_idx, :].reshape(self.num_img, self.input_depth, self.filter_h, self.filter_w)
                cp.add.at(d_inputs, 
                        (slice(None), slice(None), slice(h_start, h_start+self.filter_h), slice(w_start, w_start+self.filter_w)), 
                        patch)
                patch_idx += 1

        return d_inputs[:, :, self.pad_top:self.pad_top + self.input_h, self.pad_left:self.pad_left + self.input_w]


class MaxPoolingLayer(Layer):
    def __init__(self, pool_dim: tuple, stride: tuple, padding="valid"):
        self.built = False

        self.pool_h, self.pool_w = pool_dim
        self.pixel_stride_h, self.pixel_stride_w = stride 
        self.padding = padding

        self.output_h = None
        self.output_w = None

        self.num_img = None
        self.input_depth = None
        self.input_h = None
        self.input_w = None

        self.output_dim = None

        # Numero de bytes
        self.stride_img = None
        self.stride_depth = None
        self.stride_inputs_h = None
        self.stride_inputs_w = None

        self.max_index_h = None
        self.max_index_w = None

        self.b_reshaped = None
        self.c_reshaped = None
        self.y = None
        self.x = None

    def build(self, inputs):
        self.num_img, self.input_depth, self.input_h, self.input_w = inputs.shape
        self.byte_stride_img, self.byte_stride_depth, self.byte_stride_h, self.byte_stride_w = inputs.strides

        self.compute_output_shape()

        self.built = True

    def compute_output_shape(self):
        if self.padding == "valid":
            self.output_h = (self.input_h - self.pool_h) // self.pixel_stride_h + 1
            self.output_w = (self.input_w - self.pool_w) // self.pixel_stride_w + 1

        elif self.padding == "same":
            raise ValueError(f"Not implemented: {self.padding}")
        
        assert self.input_h >= self.pool_h, "pool_h >= input_h"
        assert self.input_w >= self.pool_w, "pool_w >= input_w"

    def precompute_backward_index(self):
        self.output_dim = (self.num_img, self.input_depth, self.output_h, self.output_w)

        b = cp.arange(self.num_img)[:, None, None, None]
        c = cp.arange(self.input_depth)[None, :, None, None]
        y = cp.arange(self.output_h)[None, None, :, None] * self.pixel_stride_h
        x = cp.arange(self.output_w)[None, None, None, :] * self.pixel_stride_w

        b = cp.broadcast_to(b, self.output_dim)
        c = cp.broadcast_to(c, self.output_dim)
        y = cp.broadcast_to(y, self.output_dim)
        x = cp.broadcast_to(x, self.output_dim)

        self.b_reshaped = b.ravel()
        self.c_reshaped = c.ravel()
        self.y = y
        self.x = x

    def forward(self, inputs: cp.ndarray, **kwargs):
        if not self.built:
            self.build(inputs)

        self.num_img = inputs.shape[0]

        windowed = as_strided(inputs, shape=(self.num_img, self.input_depth, self.output_h, self.output_w, self.pool_h, self.pool_w),
                               strides=(self.byte_stride_img, self.byte_stride_depth, self.pixel_stride_h * self.byte_stride_h, self.pixel_stride_w * self.byte_stride_w, self.byte_stride_h, self.byte_stride_w))

        max_index = cp.argmax(windowed.reshape(self.num_img, self.input_depth, self.output_h, self.output_w, -1), axis=4)
        self.max_index_h, self.max_index_w = cp.unravel_index(max_index, (self.pool_h, self.pool_w))

        return cp.max(windowed, axis=(4, 5))
    
    def backward(self, d_outputs):
        self.precompute_backward_index()

        d_inputs = cp.zeros((self.num_img, self.input_depth, self.input_h, self.input_w))

        y_offset = self.y + self.max_index_h.astype(int)
        x_offset = self.x + self.max_index_w.astype(int)

        indices = (self.b_reshaped, self.c_reshaped, y_offset.ravel(), x_offset.ravel())
        values = d_outputs.ravel()

        cp.add.at(d_inputs, indices, values)
        return d_inputs


class FlattenLayer(Layer):
    def __init__(self):
        self.inputs_dim = None
        self.output_dim = None

    def forward(self, inputs, **kwargs):
        # Aqui no podemos utilizar el metodo de build porque el tamaño del batch puede variar
        self.inputs_dim = inputs.shape
        self.output_dim = (self.inputs_dim[0], -1)

        return inputs.reshape(self.output_dim)
    
    def backward(self, d_outputs):
        return d_outputs.reshape(self.inputs_dim)





