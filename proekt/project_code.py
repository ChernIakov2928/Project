import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import time

# 1. ГЕНЕРАЦИЯ ДАННЫХ

np.random.seed(42)

total_samples = 4000
train_samples = 3000
val_samples = 1000

speed = np.random.uniform(0, 120, total_samples)
distance = np.random.uniform(0, 100, total_samples)
precipitation = np.random.uniform(0, 1, total_samples)
mass = np.random.uniform(1000, 2500, total_samples)
tire_wear = np.random.uniform(0, 1, total_samples)

brake_force = (speed / 120.0) * 0.4 + \
              ((100.0 - distance) / 100.0) * 0.3 + \
              precipitation * 0.15 + \
              ((mass - 1000.0) / 1500.0) * 0.1 + \
              tire_wear * 0.05

brake_force += np.random.normal(0, 0.02, total_samples)
brake_force = np.clip(brake_force, 0.0, 1.0)

# 2. ПРЕДОБРАБОТКА И РАЗДЕЛЕНИЕ ДАННЫХ

scaler = StandardScaler()
X_5 = np.column_stack((speed, distance, precipitation, mass, tire_wear))
X_5_scaled = scaler.fit_transform(X_5)

perm = np.random.permutation(total_samples)
X_5_shuffled = X_5_scaled[perm]
y_shuffled = brake_force[perm]

X5_train, X5_val = X_5_shuffled[:train_samples], X_5_shuffled[train_samples:]
y_train, y_val = y_shuffled[:train_samples], y_shuffled[train_samples:]

X2_train = X5_train[:, :2]
X2_val = X5_val[:, :2]


# 3. СОЗДАНИЕ ПЕРЦЕПТРОНОВ

def create_perceptron(input_dim):
    model = Sequential([
        Dense(1, activation='linear', input_shape=(input_dim,))
    ])
    model.compile(optimizer='adam', loss='mse')
    return model

perceptron_weak = create_perceptron(input_dim=2)
perceptron_strong = create_perceptron(input_dim=5)

# 4. ОБУЧЕНИЕ И ЗАМЕР ВРЕМЕНИ

epochs = 300  
batch_size = 32

print(f"\nПерцептрон на 2 параметра ")
start_time_weak = time.time()
perceptron_weak.fit(X2_train, y_train, 
                    epochs=epochs, 
                    batch_size=batch_size, 
                    validation_data=(X2_val, y_val), 
                    verbose=0)
time_weak = time.time() - start_time_weak

print(f"Перцептрон на 5 параметров ")
start_time_strong = time.time()
perceptron_strong.fit(X5_train, y_train, 
                      epochs=epochs, 
                      batch_size=batch_size, 
                      validation_data=(X5_val, y_val), 
                      verbose=0)
time_strong = time.time() - start_time_strong

# 5. РАСЧЕТ ТОЧНОСТИ 

pred_weak = perceptron_weak.predict(X2_val, verbose=0).flatten()
pred_strong = perceptron_strong.predict(X5_val, verbose=0).flatten()

tolerance = 0.1
acc_weak = np.mean(np.abs(pred_weak - y_val) <= tolerance) * 100
acc_strong = np.mean(np.abs(pred_strong - y_val) <= tolerance) * 100

print("РЕЗУЛЬТАТЫ")
print(f"Слабый перцептрон (2 пар.): Точность = {acc_weak:.1f}%, Время = {time_weak:.4f} сек.")
print(f"Сильный перцептрон (5 пар.): Точность = {acc_strong:.1f}%, Время = {time_strong:.4f} сек.")

# 6. ВИЗУАЛИЗАЦИЯ

plt.style.use('seaborn-v0_8-darkgrid')
fig = plt.figure(figsize=(12, 5))

# График 1: Время обучения
plt.subplot(1, 2, 1)
models = ['Слабый\n(2 пар.)', 'Сильный\n(5 пар.)']
times = [time_weak, time_strong]

bars_time = plt.bar(models, times, color=['#ff9999', '#66b3ff'], edgecolor='black', width=0.5)
plt.title('Время обучения', fontsize=12, fontweight='bold')
plt.ylabel('Секунды', fontsize=10)

for bar in bars_time:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.05, f'{yval:.3f} с.', 
             ha='center', va='bottom', fontsize=10, fontweight='bold')

# График 2: Точность 
plt.subplot(1, 2, 2)
accuracies = [acc_weak, acc_strong]

bars_acc = plt.bar(models, accuracies, color=['#ff9999', '#66b3ff'], edgecolor='black', width=0.5)
plt.title('Точность ', fontsize=12, fontweight='bold')
plt.ylabel('Процент верных ответов (%)', fontsize=10)
plt.ylim(0, 100)

for bar in bars_acc:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 1, f'{yval:.1f}%', 
             ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.show()