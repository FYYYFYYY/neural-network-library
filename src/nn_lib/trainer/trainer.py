import cupy as cp

import copy



class Metrics:
    # Clasificacion binaria.
    @staticmethod
    def accuracy(y_true, y_pred):
        # umbral = 0.5
        y_pred = (y_pred >= 0.5).astype(int)

        # y_true e y_pred deben ser ambos vectores de 0s y 1s.
        res = y_true - y_pred

        # return (tp + tn) / (tp + tn + fp + fn)
        return float(1 - cp.count_nonzero(res) / y_true.size)
    
    @staticmethod
    def precision(y_true, y_pred):
        # umbral = 0.5
        y_pred = (y_pred >= 0.5).astype(int)

        # y_true e y_pred deben ser ambos vectores de 0s y 1s.

        tp = cp.dot(y_true.T, y_pred)
        fp_plus_tp = cp.count_nonzero(y_pred)

        # return tp / (tp + fp)
        return float(tp / fp_plus_tp if fp_plus_tp != 0 else 0.0)
    
    @staticmethod
    def recall(y_true, y_pred):
        # umbral = 0.5
        y_pred = (y_pred >= 0.5).astype(int)

        # y_true e y_pred deben ser ambos vectores de 0s y 1s.

        tp = cp.dot(y_true.T, y_pred)
        tp_plus_fn = cp.count_nonzero(y_true)

        # return tp / (tp + fn)
        return float(tp / tp_plus_fn if tp_plus_fn != 0 else 0.0)
    
    @staticmethod
    def f1_score(y_true, y_pred):
        # umbral = 0.5
        y_pred = (y_pred >= 0.5).astype(int)

        # y_true e y_pred deben ser ambos vectores de 0s y 1s.

        tp = cp.dot(y_true.T, y_pred)
        res = y_true - y_pred

        # return 2 * precision * recall / (precision + recall) = tp / (tp + (fn + fp)/2)
        return float(tp / (tp + cp.count_nonzero(res) / 2))
    
    @staticmethod
    def roc(y_true, y_pred):
        lista_umbral = cp.linspace(0.0, 1.0, 500)

        lista_recall, lista_fpr = [], []
        for umbral in lista_umbral:
            y_pred_umbral = (y_pred >= umbral).astype(int)

            tp = int(cp.dot(y_true.T, y_pred_umbral))
            tp_plus_fn = cp.count_nonzero(y_true)

            fp = cp.sum((y_pred_umbral - y_true) > 0)
            fp_plus_tn = y_true.size - cp.count_nonzero(y_true)

            lista_recall.append(tp / tp_plus_fn if tp_plus_fn != 0 else 0.0)
            lista_fpr.append(fp / fp_plus_tn if fp_plus_tn != 0 else 0.0)

        return (lista_fpr, lista_recall)

    
    # Clasificacion multiclase.
    @staticmethod
    def accuracy_multiclass(y_true, y_pred):
        # Asumo que el formato de entrada es one-hot encoded para y_true
        # y vectores con probabilidades para y_pred

        y_true = cp.argmax(y_true, axis=1)
        y_pred = cp.argmax(y_pred, axis=1)

        # return aciertos / nº total
        return cp.mean(y_true == y_pred)
    
    @staticmethod
    def precision_macro(y_true, y_pred):
        # Asumo que el formato de entrada es one-hot encoded para y_true
        # y vectores con probabilidades para y_pred

        # Numero total de clases
        num_cls = y_true.shape[1]

        # Reformateamos a -> y = [0, 2, 1, 0, 2, 3]
        y_true = cp.argmax(y_true, axis=1)
        y_pred = cp.argmax(y_pred, axis=1)

        # tp y tp + fp como vectores
        tp = cp.bincount(y_pred[y_pred == y_true], minlength=num_cls)
        counts = cp.bincount(y_pred, minlength=num_cls)

        # calculamos el vector de precisiones controlando las divisiones por 0
        precision = cp.where(counts != 0, tp / counts, 0.0)

        return cp.mean(precision)


class Trainer:
    def __init__(self,
                 neural_network, optimizer, loss_function,
                 metrics=None,
                 early_stopping=False, patience=10,
                 monitor="validate_loss", mode="min",
                 verbose=True, print_every=1):

        self.neural_network = neural_network
        self.optimizer = optimizer
        self.loss_function = loss_function

        self.metrics = metrics if metrics is not None else []
        self.metrics_data = {"validate_loss": [], **{metric.__name__: [] for metric in self.metrics}}

        self.early_stopping = early_stopping
        self.patience = patience

        self.monitor = monitor
        self.mode = mode

        self.best_score = float("inf") if self.mode == "min" else -float("inf")
        self.best_params = copy.deepcopy(self.neural_network.get_params())
        self.epoch_without_improvement = 0

        self.verbose = verbose
        self.print_every = print_every

        self.batch_size = None

        assert self.monitor in self.metrics_data, "La funcion de early stopping no esta en metrics"
        assert self.mode in ("min", "max"), "mode debe ser min o max "

    def train_one_epoch(self, training_data):
        for X_batch, y_batch in self.batch_generator(self.batch_size, *training_data):
            output = self.neural_network.forward(X_batch, training=True)

            d_output = self.loss_function.backward(y_batch, output)  # Como varia la funcion de perdida en funcion de los outputs de la ultima capa de activacion.
            self.neural_network.backward(d_output)

            self.neural_network.update(self.optimizer)

    def batch_generator(self, batch_size: int, *data):
        num_batches = int(cp.ceil(data[0].shape[0] / batch_size))
        for i in range(num_batches):
            start = i * batch_size
            end = (i + 1) * batch_size

            yield tuple(y[start:end] for y in data)
    
    def compute_metrics_data(self, validation_data):
        X_val, y_val = validation_data
        y_val_pred = self.predict(X_val)

        self.metrics_data["validate_loss"].append(self.loss_function.forward(y_val, y_val_pred))

        for metric in self.metrics:
            self.metrics_data[metric.__name__].append(metric(y_val, y_val_pred))

    def predict(self, X):
        preds = []
        for X_batch, in self.batch_generator(self.batch_size, X):
            preds.append(self.neural_network.evaluate(X_batch))

        return cp.concatenate(preds, axis=0)
        

    def train(self, training_data: tuple[cp.ndarray, cp.ndarray], validation_data: tuple[cp.ndarray, cp.ndarray],
              epochs: int, batch_size: int):
        
        def _shuffle_dataset(data):
            indices = cp.arange(data[0].shape[0])
            cp.random.shuffle(indices)

            return tuple(y[indices] for y in data)

        def _check_early_stopping():
            score = self.metrics_data[self.monitor][-1]

            improved = (
                (self.mode == "min" and score < self.best_score) or 
                (self.mode == "max" and score > self.best_score))

            if improved:
                self.best_score = score
                self.epoch_without_improvement = 0
                self.best_params = copy.deepcopy(self.neural_network.get_params())

            else:
                self.epoch_without_improvement += 1

            return True if self.epoch_without_improvement > self.patience else False

        
        self.batch_size = batch_size

        for epoch in range(epochs):
            training_data_shuffled = _shuffle_dataset(training_data)
            self.train_one_epoch(training_data_shuffled)

            self.compute_metrics_data(validation_data)
            
            if self.early_stopping and _check_early_stopping():
                print(f"Early stopping at epoch {epoch}.")
                break

            if self.verbose and (epoch % self.print_every == 0 or epoch == epochs - 1):
                msg = f"Epoch: {epoch}" + "".join(f" | {metric}: {self.metrics_data[metric][-1]:.4f}" for metric in self.metrics_data)
                print(msg)


