import numpy as np
import matplotlib.pyplot as plt

# Установка seed для воспроизводимости
np.random.seed(42)

# 1. Генерация данных
n_samples = 100
X = np.random.randn(n_samples, 1) * 2  # Нормализованные входные данные
true_w, true_b = 3, 1
epsilon = np.random.randn(n_samples, 1) * 0.5  # Шум
y = true_w * X + true_b + epsilon

# 2. Реализация SGD с мини-батчами
def sgd_minibatch(X, y, batch_size=10, learning_rate=0.02, n_epochs=50):
    n_samples = X.shape[0]
    w, b = 10.0, 10.0  # Начальные веса
    
    # Для отслеживания истории
    w_history = [w]
    b_history = [b]
    loss_history = []
    
    for epoch in range(n_epochs):
        # Перемешиваем данные
        indices = np.random.permutation(n_samples)
        X_shuffled = X[indices]
        y_shuffled = y[indices]
        
        # Мини-батчи
        for i in range(0, n_samples, batch_size):
            X_batch = X_shuffled[i:i+batch_size]
            y_batch = y_shuffled[i:i+batch_size]
            
            # Предсказание
            y_pred = w * X_batch + b
            
            # Вычисление градиентов
            error = y_pred - y_batch
            dw = (2/len(X_batch)) * np.sum(X_batch * error)
            db = (2/len(X_batch)) * np.sum(error)
            
            # Обновление параметров
            w -= learning_rate * dw
            b -= learning_rate * db
            
            # Сохраняем историю
            w_history.append(w)
            b_history.append(b)
            
            # Вычисляем loss на всем батче
            y_pred_full = w * X_batch + b
            loss = np.mean((y_pred_full - y_batch) ** 2)
            loss_history.append(loss)
    
    return w, b, w_history, b_history, loss_history

# 3. Реализация обычного SGD (стохастический градиентный спуск)
def sgd_stochastic(X, y, learning_rate=0.02, n_epochs=50):
    n_samples = X.shape[0]
    w, b = 10.0, 10.0  # Начальные веса
    
    # Для отслеживания истории
    w_history = [w]
    b_history = [b]
    loss_history = []
    
    for epoch in range(n_epochs):
        # Перемешиваем данные
        indices = np.random.permutation(n_samples)
        X_shuffled = X[indices]
        y_shuffled = y[indices]
        
        for i in range(n_samples):
            # Берем один пример
            X_i = X_shuffled[i:i+1]
            y_i = y_shuffled[i:i+1]
            
            # Предсказание
            y_pred = w * X_i + b
            
            # Вычисление градиентов
            error = y_pred - y_i
            dw = 2 * X_i * error
            db = 2 * error
            
            # Обновление параметров
            w -= learning_rate * dw
            b -= learning_rate * db
            
            # Сохраняем историю
            w_history.append(w[0] if isinstance(w, np.ndarray) else w)
            b_history.append(b[0] if isinstance(b, np.ndarray) else b)
            
            # Вычисляем loss на текущем примере
            loss = np.mean((y_pred - y_i) ** 2)
            loss_history.append(loss)
    
    return w, b, w_history, b_history, loss_history

# 4. Обучение моделей
print("Обучение SGD с мини-батчами (batch_size=10):")
w_mini, b_mini, w_hist_mini, b_hist_mini, loss_hist_mini = sgd_minibatch(X, y, batch_size=10, learning_rate=0.02, n_epochs=50)
print(f"Финальные параметры: w = {w_mini:.4f}, b = {b_mini:.4f}")
print(f"Финальный loss: {loss_hist_mini[-1]:.6f}")
print()

print("Обучение обычного SGD (стохастического):")
w_stoch, b_stoch, w_hist_stoch, b_hist_stoch, loss_hist_stoch = sgd_stochastic(X, y, learning_rate=0.02, n_epochs=50)
print(f"Финальные параметры: w = {w_stoch:.4f}, b = {b_stoch:.4f}")
print(f"Финальный loss: {loss_hist_stoch[-1]:.6f}")

# 5. Построение графиков
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# График сходимости весов
axes[0, 0].plot(w_hist_mini, label='SGD Mini-batch', alpha=0.7)
axes[0, 0].plot(w_hist_stoch, label='SGD Stochastic', alpha=0.7)
axes[0, 0].axhline(y=true_w, color='r', linestyle='--', label='Истинное w=3')
axes[0, 0].set_xlabel('Итерации')
axes[0, 0].set_ylabel('w')
axes[0, 0].set_title('Сходимость параметра w')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# График сходимости смещения
axes[0, 1].plot(b_hist_mini, label='SGD Mini-batch', alpha=0.7)
axes[0, 1].plot(b_hist_stoch, label='SGD Stochastic', alpha=0.7)
axes[0, 1].axhline(y=true_b, color='r', linestyle='--', label='Истинное b=1')
axes[0, 1].set_xlabel('Итерации')
axes[0, 1].set_ylabel('b')
axes[0, 1].set_title('Сходимость параметра b')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# График сходимости loss
axes[1, 0].plot(loss_hist_mini, label='SGD Mini-batch', alpha=0.7)
axes[1, 0].plot(loss_hist_stoch, label='SGD Stochastic', alpha=0.7)
axes[1, 0].set_xlabel('Итерации')
axes[1, 0].set_ylabel('Loss')
axes[1, 0].set_title('Сходимость функции потерь')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)
axes[1, 0].set_yscale('log')  # Логарифмическая шкала для лучшей визуализации

# Траектория обучения на плоскости параметров
axes[1, 1].plot(w_hist_mini, b_hist_mini, 'b-', alpha=0.5, label='Mini-batch trajectory')
axes[1, 1].plot(w_hist_stoch, b_hist_stoch, 'g-', alpha=0.5, label='Stochastic trajectory')
axes[1, 1].scatter([true_w], [true_b], color='r', s=100, marker='*', label='Истинные параметры')
axes[1, 1].scatter([w_mini], [b_mini], color='b', s=50, marker='o', label='Mini-batch финал')
axes[1, 1].scatter([w_stoch], [b_stoch], color='g', s=50, marker='s', label='Stochastic финал')
axes[1, 1].set_xlabel('w')
axes[1, 1].set_ylabel('b')
axes[1, 1].set_title('Траектория обучения')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# 6. Дополнительный график: данные и финальные линии регрессии
plt.figure(figsize=(10, 6))
plt.scatter(X, y, alpha=0.5, label='Данные')
X_line = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
plt.plot(X_line, true_w * X_line + true_b, 'r-', label=f'Истинная линия: y=3x+1', linewidth=2)
plt.plot(X_line, w_mini * X_line + b_mini, 'b--', label=f'Mini-batch SGD: y={w_mini:.2f}x+{b_mini:.2f}', linewidth=2)
plt.plot(X_line, w_stoch * X_line + b_stoch, 'g--', label=f'Stochastic SGD: y={w_stoch:.2f}x+{b_stoch:.2f}', linewidth=2)
plt.xlabel('X')
plt.ylabel('y')
plt.title('Сравнение результатов обучения')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()