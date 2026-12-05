import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist

from pooling import max_pooling
from convolution import convolution
from fullycont import (
    initialize_weights,
    neuralnetwork,
    cross_entropy_loss,
    backward_propagation,
    update_weights,
    relu
)

# Load MNIST
(X_train, Y_train), (X_test, Y_test) = mnist.load_data()

X_train = X_train.astype(np.float32) / 255.0
X_test = X_test.astype(np.float32) / 255.0

# Initialize filters and weights ONCE
filters = np.random.randn(8, 3, 3) / 3
w1, b1, w2, b2 = initialize_weights()

# CNN forward feature extraction
def cnn_forward(image, filters):

    # Convolution: (28,28) -> (26,26,8)
    feature_maps = convolution(image, filters)

    # ReLU
    activation = relu(feature_maps)

    # Pooling
    pooled = max_pooling(activation)

    # Flatten: (13,13,8) -> (1352,)
    flat = pooled.flatten()

    return flat


# Training start
epochs = 5
learning_rate = 0.01
batch_size = 32
num_images = 6000
train_losses = []
train_accuracies = []
batch_losses = []

# ------------------------------------------------
# STEP 1: Extract features from ALL training images
# ------------------------------------------------

print("Extracting features from training images...")

X_features = np.zeros((num_images, 1352), dtype=np.float32)

print("Extracting features...")

for i in range(num_images):

    X_features[i] = cnn_forward(X_train[i], filters)

    if (i + 1) % 500 == 0:
        print(f"Processed {i + 1}/{num_images}")

print("Feature extraction completed!")

# ------------------------------------------------
# STEP 2: Training using mini-batches
# ------------------------------------------------

num_batches = (num_images + batch_size - 1) // batch_size

for epoch in range(epochs):

    total_loss = 0
    correct = 0

    indices = np.random.permutation(num_images)

    for batch_num in range(num_batches):

        start = batch_num * batch_size
        end = min(start + batch_size, num_images)

        batch_indices = indices[start:end]
        current_batch_size = len(batch_indices)

        dw1_total = np.zeros_like(w1)
        db1_total = np.zeros_like(b1)
        dw2_total = np.zeros_like(w2)
        db2_total = np.zeros_like(b2)

        batch_loss = 0

        for idx in batch_indices:

            flat = X_features[idx]
            actual_label = int(Y_train[idx])

            prediction, cache = neuralnetwork(
                flat, w1, b1, w2, b2
            )

            loss = cross_entropy_loss(
                prediction, actual_label
            )

            dw1, db1, dw2, db2 = backward_propagation(
                actual_label, prediction, cache
            )

            dw1_total += dw1
            db1_total += db1
            dw2_total += dw2
            db2_total += db2

            batch_loss += loss

            if np.argmax(prediction) == actual_label:
                correct += 1

        # Average gradients
        dw1_total /= current_batch_size
        db1_total /= current_batch_size
        dw2_total /= current_batch_size
        db2_total /= current_batch_size

        # Update weights once per batch
        w1, b1, w2, b2 = update_weights(
            w1, b1, w2, b2,
            dw1_total, db1_total,
            dw2_total, db2_total,
            learning_rate
        )

        total_loss += batch_loss
        batch_losses.append(batch_loss / current_batch_size)

        print(
            f"\rEpoch {epoch+1}/{epochs} | "
            f"Batch {batch_num+1}/{num_batches}",
            end=""
        )

    average_loss = total_loss / num_images
    accuracy = (correct / num_images) * 100
    train_accuracies.append(accuracy)


    train_losses.append(average_loss)
    print()
    print(
        f"Epoch {epoch+1}/{epochs} | "
        f"Loss: {average_loss:.4f} | "
        f"Accuracy: {accuracy:.2f}%"
    )

    print("-" * 50)

# Training graphs
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Epoch loss
axes[0].plot(range(1, epochs + 1), train_losses, marker="o")
axes[0].set_title("Training Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].grid(True)

# Epoch accuracy
axes[1].plot(range(1, epochs + 1), train_accuracies, marker="o")
axes[1].set_title("Training Accuracy")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy (%)")
axes[1].grid(True)

# Batch loss
axes[2].plot(batch_losses)
axes[2].set_title("Batch Loss")
axes[2].set_xlabel("Batch update")
axes[2].set_ylabel("Loss")
axes[2].grid(True)

plt.tight_layout()
plt.show()