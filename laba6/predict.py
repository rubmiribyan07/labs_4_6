# predict.py
# Загружает сохранённую модель и классифицирует выбранное изображение.

import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image

# Порядок классов в CIFAR-10
CLASS_NAMES = ['самолет', 'автомобиль', 'птица', 'кот', 'олень',
               'собака', 'лягушка', 'лошадь', 'корабль', 'грузовик']

MODEL_PATH = 'cifar10_model.keras'


def load_model(path=MODEL_PATH):
    if not os.path.exists(path):
        print(f"Файл модели не найден: {path}")
        print("Сначала запустите train_model.py")
        sys.exit(1)
    print(f"Загрузка модели из {path} ...")
    model = keras.models.load_model(path)
    print("Модель загружена.")
    return model


def preprocess(image_path):
    """Приводит любое изображение к формату CIFAR-10: 32x32 RGB, [0,1]."""
    img = Image.open(image_path).convert('RGB')
    img = img.resize((32, 32))
    arr = np.array(img).astype('float32') / 255.0
    arr = np.expand_dims(arr, axis=0)  # (1, 32, 32, 3)
    return arr


def predict_file(model, image_path):
    if not os.path.exists(image_path):
        print(f"Файл не найден: {image_path}")
        return
    x = preprocess(image_path)
    preds = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(preds))
    conf = float(preds[idx]) * 100

    print("\n" + "=" * 50)
    print(f"Файл: {image_path}")
    print(f"Предсказанный класс: {CLASS_NAMES[idx]}")
    print(f"Уверенность: {conf:.2f}%")
    print("\nТоп-3 вероятных класса:")
    top3 = np.argsort(preds)[::-1][:3]
    for i in top3:
        print(f"  {CLASS_NAMES[int(i)]:12s} — {preds[int(i)]*100:6.2f}%")
    print("=" * 50)


def choose_file_dialog():
    """Диалог выбора файла (работает в Windows/Linux/macOS с Tk)."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        path = filedialog.askopenfilename(
            title="Выберите изображение для классификации",
            filetypes=[("Изображения", "*.jpg *.jpeg *.png *.bmp *.gif"),
                       ("Все файлы", "*.*")]
        )
        root.destroy()
        return path
    except Exception as e:
        print(f"Диалог недоступен ({e}). Введите путь вручную.")
        return input("Путь к изображению: ").strip()


def main():
    model = load_model()

    # Способ 1: путь передан аргументом командной строки
    if len(sys.argv) > 1:
        predict_file(model, sys.argv[1])
        return

    # Способ 2: интерактивный режим
    print("\nВыберите способ проверки:")
    print("  1 — выбрать файл через диалоговое окно")
    print("  2 — ввести путь вручную")
    print("  3 — проверить точность на тестовой выборке CIFAR-10")
    print("  0 — выход")
    choice = input("Ваш выбор: ").strip()

    if choice == '1':
        path = choose_file_dialog()
        if path:
            predict_file(model, path)
    elif choice == '2':
        path = input("Путь к изображению: ").strip().strip('"')
        predict_file(model, path)
    elif choice == '3':
        print("Загрузка тестовой выборки CIFAR-10...")
        (_, _), (x_test, y_test) = keras.datasets.cifar10.load_data()
        x_test = x_test.astype('float32') / 255.0
        y_test = keras.utils.to_categorical(y_test, 10)
        loss, acc = model.evaluate(x_test, y_test, verbose=0)
        print(f"Точность на тесте: {acc:.4f}, loss: {loss:.4f}")
    else:
        print("Выход.")


if __name__ == "__main__":
    main()