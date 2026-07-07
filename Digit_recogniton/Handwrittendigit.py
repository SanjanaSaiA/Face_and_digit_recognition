import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import os
from keras.models import Sequential, model_from_json
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Activation
from keras.utils import to_categorical

# Function to one-hot encode labels
def flat_to_one_hot(labels):
    num_classes = np.unique(labels).shape[0]
    num_labels = labels.shape[0]
    index_offset = np.arange(num_labels) * num_classes
    labels_one_hot = np.zeros((num_labels, num_classes))
    labels_one_hot.flat[index_offset + labels.ravel()] = 1
    return labels_one_hot

# Function to load MNIST data
def get_mnist_data(validation_size=2000):
    data = pd.read_csv(r'C:\Users\ghanasree\OneDrive\Desktop\SEM2_Project\MFC\Handwriting\train.csv\train.csv')
    images = data.iloc[:, 1:].values
    labels = data['label'].values
    images = np.multiply(images, 1.0/255.0)
    labels = flat_to_one_hot(labels)
    validation_images = images[:validation_size]
    validation_labels = labels[:validation_size]
    train_images = images[validation_size:]
    train_labels = labels[validation_size:]
    train_images = train_images.reshape(train_images.shape[0], 28, 28, 1)
    validation_images = validation_images.reshape(validation_images.shape[0], 28, 28, 1)
    return (train_images, train_labels), (validation_images, validation_labels)

# Function to get the model
def get_model():
    model = Sequential()
    model.add(Conv2D(filters=32, kernel_size=(5, 5), padding='same', input_shape=(28, 28, 1)))
    model.add(Activation('relu'))
    model.add(MaxPooling2D(pool_size=(2, 2), padding='same'))
    model.add(Conv2D(filters=64, kernel_size=(5, 5), padding='same'))
    model.add(Activation('relu'))
    model.add(MaxPooling2D(pool_size=(2, 2), padding='same'))
    model.add(Flatten())
    model.add(Dense(1024))
    model.add(Activation('relu'))
    model.add(Dropout(0.5))
    model.add(Dense(10))
    model.add(Activation('softmax'))
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

# Load and preprocess data
(train_images, train_labels), (validation_images, validation_labels) = get_mnist_data()

# Get the model
model = get_model()

# Load model weights if they exist
if os.path.exists('./model_weights.weights.h5'):
    model.load_weights('model_weights.weights.h5')

# Train the model
model.fit(train_images, train_labels, batch_size=50, epochs=10, verbose=1, validation_data=(validation_images, validation_labels))

# Evaluate the model
score = model.evaluate(validation_images, validation_labels, verbose=0)
print('Validation score:', score[0])
print('Validation accuracy:', score[1])

# Save the model architecture and weights
model_json = model.to_json()
with open('model_architecture.json', 'w') as json_file:
    json_file.write(model_json)
model.save_weights('model_weights.weights.h5', overwrite=True)

# Function to get MNIST test data
def get_mnist_test_data():
    data = pd.read_csv(r'C:\Users\ghanasree\OneDrive\Desktop\SEM2_Project\MFC\Handwriting\test.csv\test.csv')
    images = data.values
    images = np.multiply(images, 1.0/255.0)
    images = images.reshape(images.shape[0], 28, 28, 1)
    return images

# Load test data
X_test = get_mnist_test_data()

# Load the trained model
model = get_model()
model.load_weights('model_weights.weights.h5')

# Predict on test data
y_test = np.argmax(model.predict(X_test, batch_size=50, verbose=1), axis=1)

# Save the predictions
np.savetxt('predictions.csv', np.c_[range(1, X_test.shape[0] + 1), y_test], delimiter=',', header='ImageId,Label', comments='', fmt='%d')
print('Predictions File Generated!')

# Visualization of predictions
def generate_grid(X_test, y_test, random_idx):
    plt.figure(figsize=(8, 8))
    for i in range(25):
        plt.subplot(5, 5, i + 1)
        plt.axis('off')
        plt.imshow(X_test[random_idx[i], :, :, 0], cmap=cm.binary)
        plt.text(0, 28, str(y_test[i]), fontsize=12, color='red')
    plt.tight_layout()
    plt.show()

# Select 25 random indices
random_idx = np.random.randint(0, X_test.shape[0], size=25)

# Predict labels for the randomly selected 25 images
y_test_random = np.argmax(model.predict(X_test[random_idx], verbose=0), axis=1)

# Display images one by one with a delay of 5 seconds
for i in range(25):
    plt.figure()
    plt.axis('off')
    plt.imshow(X_test[random_idx[i], :, :, 0], cmap=cm.binary)
    plt.text(0, 28, str(y_test_random[i]), fontsize=40, color='red')
    plt.show(block=False)
    plt.pause(5)
    plt.close()

# Display the grid of images with their predicted labels
generate_grid(X_test, y_test_random, random_idx)
