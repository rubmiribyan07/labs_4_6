# test_random.py
import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras

CLASS_NAMES = ['самолет', 'автомобиль', 'птица', 'кот', 'олень',
               'собака', 'лягушка', 'лошадь', 'корабль', 'грузовик']

# Загружаем нашу обученную модель
model = keras.models.load_model('cifar10_model.keras')

# Загружаем тестовые данные
(_, _), (x_test, y_test) = keras.datasets.cifar10.load_data()
x_norm = x_test.astype('float32') / 255.0

# Берем 9 случайных картинок для проверки
idx = np.random.choice(len(x_test), 9, replace=False)
preds = model.predict(x_norm[idx], verbose=0)

# Рисуем их в сетке 3х3
plt.figure(figsize=(9, 9))
for i, k in enumerate(idx):
    plt.subplot(3, 3, i + 1)
    plt.imshow(x_test[k])
    true_lbl = CLASS_NAMES[int(y_test[k][0])]
    pred_lbl = CLASS_NAMES[int(np.argmax(preds[i]))]

    # Зеленый цвет, если угадала, красный - если ошиблась
    color = 'green' if true_lbl == pred_lbl else 'red'
    plt.title(f"Истина: {true_lbl}\nПредск.: {pred_lbl}", color=color, fontsize=10)
    plt.axis('off')

plt.tight_layout()
plt.show()