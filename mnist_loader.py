import numpy as np
from sklearn.datasets import fetch_openml

def vectorized_result(j):
    e = np.zeros((10, 1))
    e[j] = 1.0
    return e

def load_data_wrapper():
    X, y = fetch_openml('mnist_784', version=1, return_X_y=True, as_frame=False)
    X = X / 255.0
    y = y.astype(int)

    def inputs(a):
        return [np.reshape(x, (784, 1)) for x in a]

    training_data = list(zip(inputs(X[:50000]),
                             [vectorized_result(j) for j in y[:50000]]))
    validation_data = list(zip(inputs(X[50000:60000]), y[50000:60000]))
    test_data = list(zip(inputs(X[60000:]), y[60000:]))
    return (training_data, validation_data, test_data)
