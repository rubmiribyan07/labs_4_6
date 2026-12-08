# ============================================================
# Лабораторная работа №4. Основы нейронных сетей
# Вариант 21: Smartphone-Based Recognition of Human Activities
# ============================================================

import os
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Отключаем лишние предупреждения от sklearn
warnings.filterwarnings("ignore")
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ============================================================
# 1. ЗАГРУЗКА ДАННЫХ
# ============================================================
print("[INFO] Загрузка данных из CSV...")

# Читаем файлы, которые вы положили в папку dataset
try:
    train_df = pd.read_csv("dataset/train.csv")
    test_df = pd.read_csv("dataset/test.csv")
except FileNotFoundError:
    raise FileNotFoundError("Файлы train.csv или test.csv не найдены! Убедитесь, что они лежат в папке 'dataset'.")

# Признаки (все столбцы кроме последнего)
X_train = train_df.iloc[:, :-1].values
X_test = test_df.iloc[:, :-1].values

# Метки классов (последний столбец)
y_train_raw = train_df.iloc[:, -1].values
y_test_raw = test_df.iloc[:, -1].values

# Превращаем текстовые метки в числовые (например, 'WALKING' -> 0, 'STANDING' -> 1 и т.д.)
le = LabelEncoder()
y_train = le.fit_transform(y_train_raw)
y_test = le.transform(y_test_raw)

print(f"Train: {X_train.shape}, Test: {X_test.shape}")
print(f"Классы (train): {np.unique(y_train)}")
print(f"Названия классов: {le.classes_}")

# ============================================================
# 2. МАСШТАБИРОВАНИЕ ПРИЗНАКОВ
# ============================================================
print("\n[INFO] Масштабирование признаков (StandardScaler)...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)  # fit только на train!
X_test_scaled = scaler.transform(X_test)  # test только transform!

# ============================================================
# 3. БАЗОВОЕ ОБУЧЕНИЕ ДВУХ МОДЕЛЕЙ
# ============================================================
print("\n=== Базовые модели ===")

# --- Perceptron ---
perceptron = Perceptron(max_iter=1000, random_state=RANDOM_STATE)
t0 = time.time()
perceptron.fit(X_train_scaled, y_train)
t_perc = time.time() - t0
y_pred_perc = perceptron.predict(X_test_scaled)
acc_perc = accuracy_score(y_test, y_pred_perc)
print(f"Perceptron: accuracy={acc_perc:.4f}, time={t_perc:.2f}s")

# --- MLPClassifier ---
mlp = MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, random_state=RANDOM_STATE)
t0 = time.time()
mlp.fit(X_train_scaled, y_train)
t_mlp = time.time() - t0
y_pred_mlp = mlp.predict(X_test_scaled)
acc_mlp = accuracy_score(y_test, y_pred_mlp)
print(f"MLPClassifier: accuracy={acc_mlp:.4f}, time={t_mlp:.2f}s")

print("\n--- Classification report (MLP) ---")
print(classification_report(y_test, y_pred_mlp, zero_division=0))

# ============================================================
# 4. ЭКСПЕРИМЕНТ 1: ВЛИЯНИЕ learning_rate_init (MLP, adam)
# ============================================================
print("\n=== Эксперимент 1: learning_rate_init ===")

learning_rates = [0.0001, 0.001, 0.01, 0.1]
results_lr = []

for lr in learning_rates:
    model = MLPClassifier(hidden_layer_sizes=(100,),
                          learning_rate_init=lr,
                          solver='adam',
                          max_iter=300,
                          random_state=RANDOM_STATE)
    t0 = time.time()
    model.fit(X_train_scaled, y_train)
    dt = time.time() - t0
    acc = accuracy_score(y_test, model.predict(X_test_scaled))
    results_lr.append((lr, acc, dt))
    print(f"lr={lr:<8} accuracy={acc:.4f}  time={dt:.2f}s")

# ============================================================
# 5. ЭКСПЕРИМЕНТ 2: ВЛИЯНИЕ alpha (L2-регуляризация)
# ============================================================
print("\n=== Эксперимент 2: alpha (L2) ===")

best_lr = max(results_lr, key=lambda x: x[1])[0]
print(f"[INFO] Лучший learning_rate_init = {best_lr}")

alphas = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
results_alpha = []

for a in alphas:
    model = MLPClassifier(hidden_layer_sizes=(100,),
                          alpha=a,
                          learning_rate_init=best_lr,
                          solver='adam',
                          max_iter=300,
                          random_state=RANDOM_STATE)
    t0 = time.time()
    model.fit(X_train_scaled, y_train)
    dt = time.time() - t0
    acc = accuracy_score(y_test, model.predict(X_test_scaled))
    results_alpha.append((a, acc, dt))
    print(f"alpha={a:<8} accuracy={acc:.4f}  time={dt:.2f}s")

# ============================================================
# 6. ЭКСПЕРИМЕНТ 3: ВЛИЯНИЕ solver (с защитой от падения)
# ============================================================
print("\n=== Эксперимент 3: solver ===")

best_alpha = max(results_alpha, key=lambda x: x[1])[0]
print(f"[INFO] Лучший alpha = {best_alpha}")

# sgd поставили в конец, чтобы если он упадет, мы уже имели результаты для adam и lbfgs
solvers = ['lbfgs', 'adam', 'sgd']
results_solver = []

for s in solvers:
    print(f"--> Тестируем solver: {s}...")

    # Для sgd ограничиваем количество итераций, чтобы избежать переполнения памяти
    iterations = 100 if s == 'sgd' else 300

    kwargs = dict(hidden_layer_sizes=(100,), alpha=best_alpha, solver=s, max_iter=iterations, random_state=RANDOM_STATE)
    if s != 'lbfgs':
        kwargs['learning_rate_init'] = best_lr

    model = MLPClassifier(**kwargs)

    try:
        t0 = time.time()
        model.fit(X_train_scaled, y_train)
        dt = time.time() - t0
        acc = accuracy_score(y_test, model.predict(X_test_scaled))
        results_solver.append((s, acc, dt))
        print(f"    solver={s:<6} accuracy={acc:.4f}  time={dt:.2f}s")
    except Exception as e:
        print(f"    [ОШИБКА] Solver {s} не справился: {e}")
        # Если произошла ошибка, ставим точность 0, чтобы график не сломался
        results_solver.append((s, 0.0, 0.0))

# ============================================================
# 7. ЭКСПЕРИМЕНТ 4: Perceptron — eta0
# ============================================================
print("\n=== Эксперимент 4: Perceptron ===")

eta_values = [0.01, 0.1, 1.0]
results_perc = []

for eta in eta_values:
    model = Perceptron(eta0=eta, penalty='l2', alpha=1e-4, max_iter=1000, random_state=RANDOM_STATE)
    model.fit(X_train_scaled, y_train)
    acc = accuracy_score(y_test, model.predict(X_test_scaled))
    results_perc.append((eta, acc))
    print(f"eta0={eta:<6} accuracy={acc:.4f}")

# ============================================================
# 8. ПОСТРОЕНИЕ ГРАФИКОВ
# ============================================================
print("\n[INFO] Построение графиков...")
os.makedirs("plots", exist_ok=True)

# График 1: learning_rate
plt.figure()
plt.semilogx([r[0] for r in results_lr], [r[1] for r in results_lr], marker='o')
plt.xlabel("learning_rate_init (log scale)")
plt.ylabel("Accuracy (test)")
plt.title("Влияние learning_rate_init (MLP, adam)")
plt.grid(True, which="both")
plt.savefig("plots/lr.png", dpi=150)
plt.close()

# График 2: alpha
plt.figure()
plt.semilogx([r[0] for r in results_alpha], [r[1] for r in results_alpha], marker='o', color='tab:orange')
plt.xlabel("alpha (log scale)")
plt.ylabel("Accuracy (test)")
plt.title("Влияние alpha (L2) (MLP, adam)")
plt.grid(True, which="both")
plt.savefig("plots/alpha.png", dpi=150)
plt.close()

# График 3: solver
plt.figure()
plt.bar([r[0] for r in results_solver], [r[1] for r in results_solver], color='tab:green')
plt.ylabel("Accuracy (test)")
plt.title("Влияние solver (MLP)")
plt.savefig("plots/solver.png", dpi=150)
plt.close()

# График 4: Perceptron eta0
plt.figure()
plt.plot([r[0] for r in results_perc], [r[1] for r in results_perc], marker='s', color='tab:red')
plt.xscale('log')
plt.xlabel("eta0 (log scale)")
plt.ylabel("Accuracy (test)")
plt.title("Влияние eta0 (Perceptron)")
plt.grid(True, which="both")
plt.savefig("plots/perceptron_eta.png", dpi=150)
plt.close()

# ============================================================
# 9. ИТОГОВАЯ СВОДКА И ФИНАЛЬНАЯ МОДЕЛЬ
# ============================================================
print("\n========== ИТОГИ ==========")
print(f"Базовая MLP:        {acc_mlp:.4f}")
print(f"Базовая Perceptron: {acc_perc:.4f}")
print(f"Лучший lr:          {best_lr}  (acc={max(results_lr, key=lambda x: x[1])[1]:.4f})")
print(f"Лучший alpha:       {best_alpha}  (acc={max(results_alpha, key=lambda x: x[1])[1]:.4f})")

# Ищем лучший solver (игнорируя те, что упали с ошибкой)
valid_solvers = [r for r in results_solver if r[1] > 0]
if valid_solvers:
    best_solver_tuple = max(valid_solvers, key=lambda x: x[1])
    best_solver = best_solver_tuple[0]
    print(f"Лучший solver:      {best_solver}  (acc={best_solver_tuple[1]:.4f})")
else:
    best_solver = 'adam'
    print("Не удалось обучить ни один solver.")

# Обучаем финальную модель
final_model = MLPClassifier(
    hidden_layer_sizes=(100,),
    alpha=best_alpha,
    learning_rate_init=best_lr,
    solver=best_solver,
    max_iter=500,
    random_state=RANDOM_STATE
)
final_model.fit(X_train_scaled, y_train)
final_acc = accuracy_score(y_test, final_model.predict(X_test_scaled))
print(f"\nФинальная модель (best params): accuracy = {final_acc:.4f}")

# Матрица ошибок
cm = confusion_matrix(y_test, final_model.predict(X_test_scaled))
print("\nConfusion matrix (final):")
print(cm)
print("\n[INFO] Готово! Графики сохранены в папку 'plots'.")