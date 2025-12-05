import cupy as cp
import numpy as np

class NeuralNetwork:
    def __init__(self, layers: list):
        self.layers = layers     

    def forward(self, inputs, training: bool):
        for layer in self.layers:
            inputs = layer.forward(inputs, training=training)

        return inputs
    
    def backward(self, d_outputs):
        for layer in reversed(self.layers):
            d_outputs = layer.backward(d_outputs)

    def update(self, optimizer):
        for layer in self.layers:
            parameters = layer.get_params()
            gradients = layer.get_grads()

            # Aunque en parameters haya mas keys, estas no se actualizan por este metodo 
            # solo las que comparte con gradients
            for key in gradients:
                optimizer.update(key, parameters[key], gradients[key])

    def evaluate(self, inputs):
        return self.forward(inputs, training=False)
    
    def get_params(self) -> list:
        return [layer.get_params() for layer in self.layers]
    
    def set_params(self, params_list):
        for layer, params in zip(self.layers, params_list):
            layer.set_params(params)
    
    def save(self, filename: str):
        params_list = self.get_params()
        np.savez(filename, *params_list)

        print(f"Guardado correctamente en {filename}")

    def load(self, filename: str, dummy_input: cp.ndarray):
        self.forward(dummy_input, training=False)

        loaded = np.load(filename, allow_pickle=True)

        params_list = [loaded[key].item() for key in loaded.keys()]
        self.set_params(params_list)
        
        print(f"Cargado correctamente desde {filename}")


