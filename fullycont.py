import numpy as np

# Activation function
def relu(x):
    return np.maximum(0, x)


# Softmax
def softmax(x):
    # Numerical stability
    x = x - np.max(x)

    exp_values = np.exp(x)
    probabilities = exp_values / np.sum(exp_values)
    return probabilities


# Initialize weights ONCE
def initialize_weights():

    np.random.seed(42)
    w1 = np.random.randn(1352, 128) * np.sqrt(2 / 1352)
    b1 = np.zeros(128)
    w2 = np.random.randn(128, 10) * np.sqrt(2 / 128)
    b2 = np.zeros(10)

    return w1, b1, w2, b2


# Forward propagation
def neuralnetwork(input, w1, b1, w2, b2):

    z1 = np.dot(input, w1) + b1
    a1 = relu(z1)

    z2 = np.dot(a1, w2) + b2
    a2 = softmax(z2)

    # Save intermediate values for backpropagation
    cache = (input, z1, a1, w2)

    return a2, cache


# Calculate loss
def cross_entropy_loss(prediction, actual_label):

    epsilon = 1e-15

    prediction = np.clip(
        prediction,
        epsilon,
        1 - epsilon
    )

    loss = -np.log(prediction[actual_label])

    return loss


# Backward propagation
def backward_propagation(actual_label, prediction, cache):

    input, z1, a1, w2 = cache

    # Convert actual label into one-hot encoding
    y = np.zeros(10)
    y[actual_label] = 1

    # Output layer
    dz2 = prediction - y

    dw2 = np.outer(a1, dz2)
    db2 = dz2

    # Hidden layer
    da1 = np.dot(dz2, w2.T)

    # Derivative of ReLU
    dz1 = da1 * (z1 > 0)

    dw1 = np.outer(input, dz1)
    db1 = dz1

    return dw1, db1, dw2, db2


# Update weights
def update_weights(w1, b1, w2, b2,dw1, db1, dw2, db2,learning_rate):

    w1 -= learning_rate * dw1
    b1 -= learning_rate * db1
    w2 -= learning_rate * dw2
    b2 -= learning_rate * db2

    return w1, b1, w2, b2
