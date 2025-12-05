import cupy as cp

class LossFunction:
    def forward(self, y_true, output):
        pass
    def backward(self, y_true, output):
        pass

class MSE(LossFunction):
    def forward(self, y_true, output):
        return cp.mean(cp.sum((output - y_true)**2, axis=1)) / 2
    
    def backward(self, y_true, output):
        return (output - y_true) / y_true.shape[0]

class MAE(LossFunction):
    def forward(self, y_true, output):
        return cp.mean(cp.sum(cp.abs(output - y_true), axis=1))
    
    def backward(self, y_true, output):
        return cp.sign(output - y_true) / y_true.shape[0]

class Huber(LossFunction):
    def __init__ (self, delta=1):
        self.delta = delta

    def forward(self, y_true, output):
        return cp.mean(cp.sum(cp.where(cp.abs(output - y_true) < self.delta, ((output - y_true)**2) / 2, self.delta * (cp.abs(output - y_true) - self.delta / 2)), axis=1))
    
    def backward(self, y_true, output):
        return cp.where(cp.abs(output - y_true) < self.delta, (output - y_true) / y_true.shape[0], self.delta * cp.sign(output - y_true) / y_true.shape[0])

class CrossEntropy(LossFunction):
    def __init__(self, softmax_simplification=False):
        self.eps = 1e-15
        self.softmax_simplification = softmax_simplification

    def forward(self, y_true, output):
        return -cp.mean(cp.sum(y_true * cp.log(cp.clip(output, self.eps, 1. - self.eps)), axis=1))
    
    def backward(self, y_true, output):
        # Esto solo funciona si lo juntamos con Softmax. Este resultado es d_activate no d_output como en el resto de funciones de perdida.
        # Este resultado solo funciona si es one-hot encoded.
        if self.softmax_simplification:
            return (output - y_true) / y_true.shape[0]
        
        else:
            raise NotImplementedError("CrossEntropy sin simplificación no está implementado.")
    
class BinaryCrossEntropy(LossFunction):
    def __init__(self, sigmoid_simplification=False):
        self.eps = 1e-15
        self.sigmoid_simplification = sigmoid_simplification

    def forward(self, y_true, output):
        return -cp.mean(y_true * cp.log(output + self.eps) + (1 - y_true) * cp.log(1 - output + self.eps))
    
    def backward(self, y_true, output):
        if self.sigmoid_simplification:
            return output - y_true
        
        else:
            return ((1 - y_true) / (1 - output) - y_true / output) / y_true.shape[0]


