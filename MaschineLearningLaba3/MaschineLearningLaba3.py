import pandas as pd
import numpy as np

# 1. Загружаем данные
df = pd.read_csv('hour.csv')

# Посмотрим на первые 5 строк, чтобы убедиться, что всё загрузилось правильно
print("Первые 5 строк датасета:")
print(df.head())
print("-" * 50)

# 2. Выбираем признаки (X) и целевую переменную (y)
# Мы берем числовые признаки, которые есть в датасете
features = ['season', 'yr', 'mnth', 'hr', 'holiday', 'weekday', 'workingday', 'weathersit', 'temp', 'atemp', 'hum', 'windspeed']
target = 'cnt'

X = df[features].values
y = df[target].values

print(f"Размер матрицы признаков X: {X.shape}")
print(f"Размер целевой переменной y: {y.shape}")

# --- ШАГ 2: Ручное разделение на обучающую и тестовую выборки ---

# Задаем seed (зерно), чтобы при каждом запуске данные делились одинаково
np.random.seed(42)

# Создаем массив индексов от 0 до количества строк и перемешиваем его
indices = np.random.permutation(len(X))

# Определяем, сколько строк пойдет в тест (20%)
test_size = 0.2
split_idx = int(len(X) * (1 - test_size)) # 80% - это индекс разделения

# Берем первые 80% перемешанных индексов для обучения, остальные 20% - для теста
train_indices = indices[:split_idx]
test_indices = indices[split_idx:]

# Формируем сами выборки по этим индексам
X_train, X_test = X[train_indices], X[test_indices]
y_train, y_test = y[train_indices], y[test_indices]

print("-" * 50)
print("РЕЗУЛЬТАТ РАЗДЕЛЕНИЯ:")
print(f"Обучающая выборка (X_train, y_train): {X_train.shape[0]} строк")
print(f"Тестовая выборка (X_test, y_test):    {X_test.shape[0]} строк")

# Импортируем модель линейной регрессии и метрики для оценки
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

print("-" * 50)
print("ШАГ 3: ЛИНЕЙНАЯ РЕГРЕССИЯ")

# 1. Создаем и обучаем модель
lin_reg = LinearRegression()
lin_reg.fit(X_train, y_train)

# 2. Делаем предсказания на обучающей и тестовой выборках
y_train_pred = lin_reg.predict(X_train)
y_test_pred = lin_reg.predict(X_test)

# 3. Считаем метрики качества (R2 и MSE)
r2_train = r2_score(y_train, y_train_pred)
r2_test = r2_score(y_test, y_test_pred)
mse_test = mean_squared_error(y_test, y_test_pred)

# 4. Выводим результаты
print(f"Коэффициент детерминации (R2) на Train: {r2_train:.4f}")
print(f"Коэффициент детерминации (R2) на Test:  {r2_test:.4f}")
print(f"Среднеквадратичная ошибка (MSE) на Test: {mse_test:.2f}")

import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures

print("-" * 50)
print("ШАГ 4: ПОЛИНОМИАЛЬНАЯ РЕГРЕССИЯ")

degrees = [1, 2, 3]  # Степени полинома
train_scores = []
test_scores = []

for d in degrees:
    # 1. Генерируем полиномиальные признаки
    poly = PolynomialFeatures(degree=d, include_bias=False)
    X_train_poly = poly.fit_transform(X_train)
    X_test_poly = poly.transform(X_test)

    # 2. Обучаем модель
    model = LinearRegression()
    model.fit(X_train_poly, y_train)

    # 3. Оцениваем
    r2_train = r2_score(y_train, model.predict(X_train_poly))
    r2_test = r2_score(y_test, model.predict(X_test_poly))

    train_scores.append(r2_train)
    test_scores.append(r2_test)

    print(f"Степень полинома {d}: Train R2 = {r2_train:.4f}, Test R2 = {r2_test:.4f}")

# 4. Строим график
plt.figure(figsize=(8, 5))
plt.plot(degrees, train_scores, marker='o', label='Train R²', color='blue')
plt.plot(degrees, test_scores, marker='s', label='Test R²', color='red')
plt.xlabel('Степень полинома')
plt.ylabel('R² Score')
plt.title('Зависимость точности от степени полинома')
plt.xticks(degrees)
plt.legend()
plt.grid(True)
plt.show()

from sklearn.linear_model import Ridge

print("-" * 50)
print("ШАГ 5: РЕГУЛЯРИЗАЦИЯ (RIDGE)")

# Задаем сетку значений для коэффициента регуляризации
alphas = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
ridge_train_scores = []
ridge_test_scores = []

for a in alphas:
    # Создаем и обучаем модель Ridge
    ridge = Ridge(alpha=a)
    ridge.fit(X_train, y_train)

    # Оцениваем
    r2_train = r2_score(y_train, ridge.predict(X_train))
    r2_test = r2_score(y_test, ridge.predict(X_test))

    ridge_train_scores.append(r2_train)
    ridge_test_scores.append(r2_test)

    print(f"Alpha = {a:6.2f}: Train R2 = {r2_train:.4f}, Test R2 = {r2_test:.4f}")

# Строим график (используем semilogx для логарифмической шкалы по X)
plt.figure(figsize=(8, 5))
plt.semilogx(alphas, ridge_train_scores, marker='o', label='Train R²', color='blue')
plt.semilogx(alphas, ridge_test_scores, marker='s', label='Test R²', color='red')
plt.xlabel('Коэффициент регуляризации Alpha (лог. шкала)')
plt.ylabel('R² Score')
plt.title('Зависимость точности от коэффициента регуляризации (Ridge)')
plt.legend()
plt.grid(True)
plt.show()