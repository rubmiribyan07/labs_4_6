# train_model.py
# Лабораторная работа №6. Сверточные сети.
# Обучение CNN на CIFAR-10 и сохранение модели в файл.

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

print("TensorFlow version:", tf.__version__)

# ---------- 1. Загрузка данных ----------
(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()

# Нормализация пикселей к [0, 1]
x_train = x_train.astype("float32") / 255.0
x_test  = x_test.astype("float32")  / 255.0

# One-hot кодирование меток
y_train = keras.utils.to_categorical(y_train, 10)
y_test  = keras.utils.to_categorical(y_test, 10)

print("Train shape:", x_train.shape, y_train.shape)
print("Test shape: ", x_test.shape,  y_test.shape)

# ---------- 2. Модель ----------
model = keras.Sequential([
    layers.Input(shape=(32, 32, 3)),

    layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),

    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax'),
])

model.summary()

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# ---------- 3. Обучение ----------
history = model.fit(
    x_train, y_train,
    batch_size=64,
    epochs=10,
    validation_split=0.1,
    verbose=1
)

# ---------- 4. Оценка ----------
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\nТочность на тестовых данных: {test_acc:.4f}")

# ---------- 5. Сохранение ----------
model.save('cifar10_model.keras')
print("Модель сохранена в файл: cifar10_model.keras")