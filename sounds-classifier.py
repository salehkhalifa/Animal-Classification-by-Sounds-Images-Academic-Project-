import os
import numpy as np
import librosa
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import random
import pygame
from fuzzy_logic import *

classes = ['Bear', 'Cat', 'Chicken', 'Cow', 'Dog', 'Donkey', 'Elephant', 'Frog', 'Horse', 'Lions', 'Monkey', 'Sheep']

def load_audio_files(classes):
    data = []
    labels = []
    base_path = os.path.dirname(os.path.realpath(__file__))

    for label, animal in enumerate(classes):
        folder_path = os.path.join(base_path, animal)
        if not os.path.exists(folder_path):
            print(f"Warning: Folder {animal} does not exist in path: {base_path}")
            continue

        for audio_file in os.listdir(folder_path):
            file_path = os.path.join(folder_path, audio_file)
            try:
                audio, sr = librosa.load(file_path)
                mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
                mfccs = np.mean(mfccs.T, axis=0)
                data.append(mfccs)
                labels.append(label)
            except Exception as e:
                print(f"Error loading {file_path}: {e}")
    
    return np.array(data), np.array(labels)

def split_data(data, labels, test_size=0.2):
    indices = np.arange(data.shape[0])
    np.random.shuffle(indices)
    test_indices = indices[:int(test_size * len(indices))]
    train_indices = indices[int(test_size * len(indices)):]
    return (data[train_indices], labels[train_indices]), (data[test_indices], labels[test_indices])

def build_model(input_shape, num_classes):
    model = models.Sequential()
    model.add(layers.Dense(512, activation='relu', input_shape=input_shape))
    model.add(layers.Dense(256, activation='relu'))
    model.add(layers.Dense(num_classes, activation='softmax'))
    return model

data, labels = load_audio_files(classes)
(train_data, train_labels), (test_data, test_labels) = split_data(data, labels)

model = build_model((40,), len(classes))
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

model.fit(train_data, train_labels, epochs=150, batch_size=32, validation_split=0.1)

test_loss, test_acc = model.evaluate(test_data, test_labels)
print(f"Overall Test accuracy: {test_acc:.2f}")

test_folder_name = "Test"

def test_random_voices(test_folder_name, model, classes, num_samples=5):
    test_folder = os.path.join(os.path.dirname(os.path.realpath(__file__)), test_folder_name)
    audio_files = os.listdir(test_folder)
    sampled_files = random.sample(audio_files, num_samples)
    pygame.init()

    correct_predictions = 0
    for audio_file in sampled_files:
        file_path = os.path.join(test_folder, audio_file)
        try:
            audio, sr = librosa.load(file_path)
            mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
            mfccs = np.mean(mfccs.T, axis=0)
            mfccs = np.reshape(mfccs, (1, -1))
            prediction = model.predict(mfccs)
            predicted_label = np.argmax(prediction)

            predicted_animal = classes[predicted_label]
            analyze_with_fuzzy(predicted_animal)
            
            pygame.mixer.music.load(file_path)
            pygame.mixer.music.play()

            actual_label = 0

            if actual_label == predicted_label:
                correct_predictions += 1

            plt.figure(figsize=(10, 5))
            plt.title(f'File: {audio_file}\nPredicted: {classes[predicted_label]}\nAccuracy: {test_acc:.2f}')
            plt.bar(classes, prediction.flatten())
            plt.xlabel('Labels')
            plt.ylabel('Probability')
            plt.show()

            while pygame.mixer.music.get_busy():
                pygame.time.Clock().tick(10)
        except Exception as e:
            print(f"Error loading {file_path}: {e}")

    current_accuracy = correct_predictions / num_samples
    print(f"Current Test Session Accuracy: {current_accuracy:.2f}")

test_random_voices(test_folder_name, model, classes, num_samples=20)