import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.utils import to_categorical

# Load dataset
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Normalize
x_train = x_train / 255.0
x_test = x_test / 255.0

# One-hot encoding
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

# Build MLP model
model = Sequential([
    Flatten(input_shape=(28,28)),
    Dense(128, activation='relu'),
    Dense(10, activation='softmax')
])

# Compile model
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Train model
history = model.fit(x_train, y_train,
                    epochs=5,
                    validation_split=0.2)

# Evaluate
test_loss, test_acc = model.evaluate(x_test, y_test)

print("Test Accuracy:", test_acc)

# Plot loss
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title("Training vs Validation Loss")
plt.legend(["Train","Validation"])
plt.show()

#CNN
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.utils import to_categorical

# Load dataset
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Reshape for CNN
x_train = x_train.reshape(-1,28,28,1) / 255.0
x_test = x_test.reshape(-1,28,28,1) / 255.0

# One-hot encoding
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

# Build CNN model
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    MaxPooling2D((2,2)),
    Flatten(),
    Dense(128, activation='relu'),
    Dense(10, activation='softmax')
])

# Compile model
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Train model
history = model.fit(x_train, y_train,
                    epochs=5,
                    validation_split=0.2)

# Evaluate
test_loss, test_acc = model.evaluate(x_test, y_test)

print("Test Accuracy:", test_acc)

# Plot accuracy
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.legend(["Train","Validation"])
plt.title("Accuracy")
plt.show()

#TL
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.applications import MobileNetV2

# Load dataset
(x_train, y_train), (x_test, y_test) = cifar10.load_data()

# Normalize
x_train = x_train / 255.0
x_test = x_test / 255.0

# One-hot encoding
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

# Load pretrained model
base_model = MobileNetV2(weights='imagenet',
                         include_top=False,
                         input_shape=(32,32,3))

# Freeze layers
base_model.trainable = False

# Add new layers
model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(10, activation='softmax')
])

# Compile model
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Train model
model.fit(x_train, y_train,
          epochs=3,
          validation_split=0.2)

# Evaluate
print("Transfer Learning Accuracy:")
model.evaluate(x_test, y_test)

#CMP:

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.applications import MobileNetV2

# Load dataset
(x_train, y_train), (x_test, y_test) = cifar10.load_data()

# Normalize
x_train = x_train / 255.0
x_test = x_test / 255.0

# One-hot encoding
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

# ==================================================
# 1️⃣ CNN FROM SCRATCH
# ==================================================

cnn_model = models.Sequential([
    layers.Conv2D(32,(3,3),activation='relu',input_shape=(32,32,3)),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(128,activation='relu'),
    layers.Dense(10,activation='softmax')
])

cnn_model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

cnn_model.fit(x_train, y_train, epochs=3, verbose=0)

cnn_acc = cnn_model.evaluate(x_test, y_test, verbose=0)[1]

# ==================================================
# 2️⃣ TRANSFER LEARNING
# ==================================================

base_model = MobileNetV2(weights='imagenet',
                         include_top=False,
                         input_shape=(32,32,3))

base_model.trainable = False

transfer_model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(10,activation='softmax')
])

transfer_model.compile(optimizer='adam',
                       loss='categorical_crossentropy',
                       metrics=['accuracy'])

transfer_model.fit(x_train, y_train, epochs=3, verbose=0)

transfer_acc = transfer_model.evaluate(x_test, y_test, verbose=0)[1]

# ==================================================
# Comparison
# ==================================================

print("CNN Accuracy:", cnn_acc)
print("Transfer Learning Accuracy:", transfer_acc)

#PA

import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical

# Load dataset
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Normalize
x_train = x_train.reshape(-1,28,28,1) / 255.0
x_test = x_test.reshape(-1,28,28,1) / 255.0

# One-hot encoding
y_train = to_categorical(y_train,10)
y_test = to_categorical(y_test,10)

# Build CNN
model = models.Sequential([
    layers.Conv2D(32,(3,3),activation='relu',input_shape=(28,28,1)),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(128,activation='relu'),
    layers.Dense(10,activation='softmax')
])

# Change learning rate here for analysis
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Train model
history = model.fit(x_train, y_train,
                    epochs=5,
                    validation_split=0.2)

# Evaluate
model.evaluate(x_test, y_test)

# Plot Loss
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.legend(["Train","Validation"])
plt.title("Loss Curve")
plt.show()

# Plot Accuracy
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.legend(["Train","Validation"])
plt.title("Accuracy Curve")
plt.show()

#yolo objdect

from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt

# Load pretrained YOLO model (trained on COCO dataset)
model = YOLO("yolov8n.pt")

# Load image
image_path = "image.jpg"   # change to your image
image = cv2.imread(image_path)

# Perform detection
results = model(image)

# Get annotated image
annotated_image = results[0].plot()

# Show image
plt.imshow(cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.show()

# Print detected objects
for box in results[0].boxes:
    print("Object:", model.names[int(box.cls)])
    print("Confidence:", float(box.conf))
    print("------")

#RNN

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense
from tensorflow.keras.utils import to_categorical

# Sample text data
text = "deep learning"

# Convert characters to numbers
tokenizer = tf.keras.preprocessing.text.Tokenizer(char_level=True)
tokenizer.fit_on_texts([text])

sequence = tokenizer.texts_to_sequences([text])[0]

# Prepare input-output pairs
X, y = [], []

for i in range(len(sequence)-1):
    X.append(sequence[i])
    y.append(sequence[i+1])

X = np.array(X).reshape(-1,1,1)
y = to_categorical(y)

# Build Simple RNN
model = Sequential([
    SimpleRNN(20, input_shape=(1,1)),
    Dense(y.shape[1], activation='softmax')
])

model.compile(optimizer='adam',
              loss='categorical_crossentropy')

# Train
model.fit(X, y, epochs=10, verbose=0)

print("Simple RNN Training Completed")
#LSTM

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

def LSTM():

    # ==========================
    # TEXT DATASET
    # ==========================

    text = 'deep learning lab exam tensorflow rnn lstm gru model prediction' * 20

    # Unique characters
    chars = sorted(list(set(text)))
    char_to_int = dict((c,i) for i,c in enumerate(chars))

    # ==========================
    # CREATE SEQUENCES
    # ==========================

    x = []
    y = []

    seq_length = 10

    for i in range(len(text) - seq_length):

        seq = text[i:i+seq_length]
        label = text[i+seq_length]

        x.append([char_to_int[c] for c in seq])
        y.append(char_to_int[label])

    x = np.array(x)
    y = np.array(y)

    # Normalize input
    x = x / float(len(chars))

    # Reshape for LSTM (samples, timesteps, features)
    x = np.reshape(x, (x.shape[0], seq_length, 1))

    # Convert output to categorical
    y = tf.keras.utils.to_categorical(y)

    # ==========================
    # BUILD LSTM MODEL
    # ==========================

    model = tf.keras.Sequential([
        layers.LSTM(32, input_shape=(seq_length,1)),
        layers.Dense(y.shape[1], activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    # ==========================
    # TRAIN MODEL
    # ==========================

    history = model.fit(x, y, epochs=5, verbose=1)

    print("Final Loss:", history.history['loss'][-1])
    print("Final Accuracy:", history.history['accuracy'][-1])


# CALL FUNCTION
LSTM()

#GEU

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

def GRU():

    # ==========================
    # TEXT DATASET
    # ==========================

    text = 'deep learning lab exam tensorflow rnn lstm gru model prediction' * 20

    chars = sorted(list(set(text)))
    char_to_int = dict((c,i) for i,c in enumerate(chars))

    # ==========================
    # CREATE SEQUENCES
    # ==========================

    x = []
    y = []

    seq_length = 10

    for i in range(len(text) - seq_length):

        seq = text[i:i+seq_length]
        label = text[i+seq_length]

        x.append([char_to_int[c] for c in seq])
        y.append(char_to_int[label])

    x = np.array(x)
    y = np.array(y)

    # Normalize
    x = x / float(len(chars))

    # Reshape for GRU
    x = np.reshape(x, (x.shape[0], seq_length, 1))

    # Convert output to categorical
    y = tf.keras.utils.to_categorical(y)

    # ==========================
    # BUILD GRU MODEL
    # ==========================

    model = tf.keras.Sequential([
        layers.GRU(32, input_shape=(seq_length,1)),
        layers.Dense(y.shape[1], activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    # ==========================
    # TRAIN MODEL
    # ==========================

    history = model.fit(x, y, epochs=5, verbose=1)

    print("Final Loss:", history.history['loss'][-1])
    print("Final Accuracy:", history.history['accuracy'][-1])


# CALL FUNCTION
GRU()

#GAN

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras import layers

# ==========================
# LOAD DATASET
# ==========================

(x_train, _), (_, _) = tf.keras.datasets.mnist.load_data()

x_train = x_train[:10000] / 255.0
x_train = x_train.reshape(-1, 784)

# ==========================
# BUILD GENERATOR
# ==========================

generator = tf.keras.Sequential([
    layers.Dense(128, activation='relu', input_shape=(100,)),
    layers.Dense(784, activation='sigmoid')
])

# ==========================
# BUILD DISCRIMINATOR
# ==========================

discriminator = tf.keras.Sequential([
    layers.Dense(128, activation='relu', input_shape=(784,)),
    layers.Dense(1, activation='sigmoid')
])

discriminator.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# ==========================
# GENERATE FAKE IMAGE
# ==========================

noise = np.random.normal(0, 1, (1, 100))

fake_image = generator.predict(noise)

# Show generated image
plt.imshow(fake_image.reshape(28,28), cmap='gray')
plt.title("Generated Image")
plt.axis('off')
plt.show()
