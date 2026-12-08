import os
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
import matplotlib.pyplot as plt
from fuzzy_logic import *


dataset_path = r"path\animals-images" # path is a path of animals images on device

img_height = 180
img_width = 180
batch_size = 32


train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    dataset_path,
    validation_split=0.1,
    subset="training",
    seed=123,
    image_size=(img_height, img_width),
    batch_size=batch_size)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    dataset_path,
    validation_split=0.1,
    subset="validation",
    seed=123,
    image_size=(img_height, img_width),
    batch_size=batch_size)

class_names = train_ds.class_names
print("Classes:", class_names)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)


normalization_layer = layers.Rescaling(1./255)


model = models.Sequential([
    normalization_layer,
    layers.Conv2D(32, 3, activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(128, 3, activation='relu'),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(len(class_names), activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10
)




def predict(image_path):

    actual_label = os.path.basename(os.path.dirname(image_path))

    original_img = Image.open(image_path)

    img_height, img_width = model.input_shape[1:3]
    resized_img = original_img.resize((img_width, img_height))
    img_array = img_to_array(resized_img)
    img_array = tf.expand_dims(img_array, 0)

    loss, acc = model.evaluate(val_ds)
    predictions = model.predict(img_array)
    predicted_index = np.argmax(predictions)
    predicted_label = class_names[predicted_index]
    
    analyze_with_fuzzy(predicted_label)
    

    plt.figure(figsize=(5, 5))
    plt.imshow(original_img)
    plt.axis('off')
    plt.title(
        f"Actual: {actual_label}\nPredicted: {predicted_label}\nAccuracy: {acc*100:.2f}%",
        fontsize=12,
        color="green" if predicted_label.lower() == actual_label.lower() else "red"
    )
    plt.show()

predict(r"path\animals-images\Sheep\14.png")


