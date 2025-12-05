import cupy as cp

from nn_lib.layer.layer import Layer


class Sigmoid(Layer):
    def __init__(self, binary_cross_entropy_simplification=False):
        self.output = None
        self.binary_cross_entropy_simplification = binary_cross_entropy_simplification

    def forward(self, z: cp.ndarray, **kwargs):
        self.output = 1 / (1 + cp.exp(-z))
        return self.output
    
    def backward(self, d_output: cp.ndarray):
        if self.binary_cross_entropy_simplification:
            return d_output  # Passthrough
        
        else:
            return self.output * (1 - self.output) * d_output  # return d_activation

class Tanh(Layer):
    def __init__(self):
        self.output = None

    def forward(self, z: cp.ndarray, **kwargs):
        self.output = cp.tanh(z)
        return self.output
    
    def backward(self, d_output: cp.ndarray):
        return (1 - self.output ** 2) * d_output
    
class ReLU(Layer):
    def __init__(self):
        self.z = None

    def forward(self, z: cp.ndarray, **kwargs):
        self.z = z
        return cp.maximum(0, z)
    
    def backward(self, d_output: cp.ndarray):
        return cp.where(self.z > 0, 1, 0) * d_output
    
class LeakyReLU(Layer):
    def __init__(self, alpha):
        self.alpha = alpha
        self.z = None

    def forward(self, z: cp.ndarray, **kwargs):
        self.z = z
        return cp.where(z > 0, z, self.alpha * z)
    
    def backward(self, d_output: cp.ndarray):
        return cp.where(self.z > 0, 1, self.alpha) * d_output
    
class Elu(Layer):
    def __init__(self, alpha):
        self.alpha = alpha
        self.z = None

    def forward(self, z: cp.ndarray, **kwargs):
        self.z = z
        return cp.where(z > 0, z, self.alpha * (cp.exp(z) - 1))
    
    def backward(self, d_output: cp.ndarray):
        return cp.where(self.z > 0, 1, self.alpha * cp.exp(self.z)) * d_output
    
class Swish(Layer):
    def __init__(self):
        self.sigmoid = None
        self.output = None

    def forward(self, z: cp.ndarray, **kwargs):
        self.sigmoid = 1 / (1 + cp.exp(-z))
        self.output = z * self.sigmoid
        return self.output
    
    def backward(self, d_output: cp.ndarray):
        return (self.sigmoid + self.output * (1 - self.sigmoid)) * d_output

class Softmax(Layer):
    def __init__(self, cross_entropy_simplification=False):
        self.cross_entropy_simplification = cross_entropy_simplification
    
    def forward(self, z: cp.ndarray, **kwargs):
        exp_z = cp.exp(z - cp.max(z, axis=1, keepdims=True))
        return exp_z / cp.sum(exp_z, axis=1, keepdims=True)
    
    def backward(self, d_output):
        if self.cross_entropy_simplification:
            return d_output  # Passthrough
        else:
            raise NotImplementedError


