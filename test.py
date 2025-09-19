import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.sparse import csr_matrix
import seaborn as sns
from pylab import rcParams
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.layers import Input, Embedding, Flatten, Dot, Dense, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import AdamW
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras import regularizers

# Настройка отображения
rcParams['figure.figsize'] = 12, 8
plt.style.use('seaborn-v0_8')
np.random.seed(42)
tf.random.set_seed(42)

print("=== ЛАБОРАТОРНАЯ РАБОТА 4: РЕКОМЕНДАТЕЛЬНЫЕ СИСТЕМЫ ===")
print("Датасет: Netflix Prize Data")
print("Группа: 5+6")
print("=" * 60)

# Проверка доступности GPU
print("Доступные устройства:", tf.config.list_physical_devices('GPU'))

# =============================================================================
# 1. ЗАГРУЗКА И АНАЛИЗ ДАННЫХ
# =============================================================================

print("\n1. ЗАГРУЗКА И ПРЕДВАРИТЕЛЬНЫЙ АНАЛИЗ ДАННЫХ")
print("-" * 50)

def load_netflix_data(file_paths):
    data = []
    for file_path in file_paths:
        with open(file_path, 'r') as f:
            movie_id = None
            for line in f:
                line = line.strip()
                if line.endswith(':'):
                    movie_id = int(line[:-1])
                else:
                    user_id, rating, date = line.split(',')
                    data.append([int(user_id), movie_id, float(rating), date])
    return pd.DataFrame(data, columns=['userId', 'movieId', 'rating', 'timestamp'])

def load_movie_titles(file_path):
    data = []
    with open(file_path, 'r', encoding='ISO-8859-1') as f:
        for line in f:
            parts = line.strip().split(',', 2)
            if len(parts) == 3:
                movie_id, year, title = parts
                try:
                    movie_id = int(movie_id)
                    year = float(year) if year else np.nan
                    data.append([movie_id, year, title])
                except ValueError:
                    print(f"Пропущена строка с некорректными данными: {line.strip()}")
            else:
                print(f"Пропущена строка с неверным форматом: {line.strip()}")
    return pd.DataFrame(data, columns=['movieId', 'year', 'title'])

# Загрузка данных
file_paths = ['combined_data_1.txt']
df = load_netflix_data(file_paths)

# Выбор 100,000 пользователей с сохранением разнообразия
user_counts = df['userId'].value_counts()
bins = [0, 10, 50, 100, 500, np.inf]
labels = ['very_low', 'low', 'medium', 'high', 'very_high']
user_counts_binned = pd.cut(user_counts, bins=bins, labels=labels, include_lowest=True)
bin_proportions = user_counts_binned.value_counts(normalize=True)

selected_users = []
for label in labels:
    proportion = bin_proportions.get(label, 0)
    n_users = int(proportion * 100_000)
    users_in_bin = user_counts[user_counts_binned == label].index
    if len(users_in_bin) > 0:
        selected = np.random.choice(users_in_bin, size=min(n_users, len(users_in_bin)), replace=False)
        selected_users.extend(selected)

if len(selected_users) > 100_000:
    selected_users = selected_users[:100_000]
elif len(selected_users) < 100_000:
    additional_users = np.random.choice(
        user_counts.index.difference(selected_users),
        size=100_000 - len(selected_users),
        replace=False
    )
    selected_users.extend(additional_users)

df = df[df['userId'].isin(selected_users)]

# Фильтрация фильмов (≥50 оценок)
min_movie_ratings = 50
movie_counts = df['movieId'].value_counts()
df = df[df['movieId'].isin(movie_counts[movie_counts >= min_movie_ratings].index)]

# Ограничение до 100,000 записей
if len(df) > 100_000:
    df = df.sample(n=100_000, random_state=42)

# Нормализация рейтингов в диапазон [0, 1]
min_rating, max_rating = 1, 5
df['rating_normalized'] = (df['rating'] - min_rating) / (max_rating - min_rating)

# Загрузка названий фильмов
movie_titles = load_movie_titles('movie_titles.csv')

print(f"Размер отфильтрованного датасета: {df.shape}")
print(f"Количество уникальных пользователей: {df['userId'].nunique()}")
print(f"Количество уникальных фильмов: {df['movieId'].nunique()}")
print(f"Диапазон рейтингов: {df['rating'].min()} - {df['rating'].max()}")
print(f"Количество загруженных фильмов: {len(movie_titles)}")

print("\nПервые 10 записей данных:")
print(df.head(10))
print("\nПервые 10 записей названий фильмов:")
print(movie_titles.head(10))

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
df['rating'].hist(bins=5, alpha=0.7, color='skyblue', edgecolor='black')
plt.title('Распределение рейтингов')
plt.xlabel('Рейтинг')
plt.ylabel('Частота')

plt.subplot(1, 2, 2)
user_activity = df.groupby('userId').size()
plt.hist(user_activity, bins=30, alpha=0.7, color='lightcoral', edgecolor='black')
plt.title('Активность пользователей')
plt.xlabel('Количество оценок на пользователя')
plt.ylabel('Количество пользователей')
plt.tight_layout()
plt.savefig('ratings_distribution.png')
plt.close()

# =============================================================================
# 2. СОЗДАНИЕ МАТРИЦЫ ОБРАТНОЙ СВЯЗИ
# =============================================================================

print("\n2. СОЗДАНИЕ МАТРИЦЫ ОБРАТНОЙ СВЯЗИ")
print("-" * 50)

users = df['userId'].unique()
movies = df['movieId'].unique()
userid2idx = {o: i for i, o in enumerate(users)}
movieid2idx = {o: i for i, o in enumerate(movies)}

df_mapped = df.copy()
df_mapped['userId'] = df_mapped['userId'].apply(lambda x: userid2idx[x])
df_mapped['movieId'] = df_mapped['movieId'].apply(lambda x: movieid2idx[x])

rows = df_mapped['userId'].values
cols = df_mapped['movieId'].values
data = df_mapped['rating'].values
util_matrix = csr_matrix((data, (rows, cols)), shape=(len(users), len(movies)))

print(f"Размер матрицы обратной связи: {util_matrix.shape}")
sparsity = (1 - util_matrix.nnz / (util_matrix.shape[0] * util_matrix.shape[1])) * 100
print(f"Разреженность матрицы: {sparsity:.2f}%")
print(f"Заполненных ячеек: {util_matrix.nnz} из {util_matrix.shape[0] * util_matrix.shape[1]}")

# =============================================================================
# 3. ПОДГОТОВКА ДАННЫХ ДЛЯ ОБУЧЕНИЯ
# =============================================================================

print("\n3. ПОДГОТОВКА ДАННЫХ ДЛЯ НЕЙРОСЕТЕВЫХ МОДЕЛЕЙ")
print("-" * 50)

X = df_mapped[['userId', 'movieId']].values
y = df_mapped['rating_normalized'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)

print(f"Размер обучающей выборки: {X_train.shape[0]}")
print(f"Размер тестовой выборки: {X_test.shape[0]}")

assert X_train.shape[0] <= 80_000, "Обучающая выборка превышает 80,000 записей!"

train_dataset = tf.data.Dataset.from_tensor_slices(
    ((X_train[:, 0], X_train[:, 1]), y_train)
).batch(1024).prefetch(tf.data.AUTOTUNE)

test_dataset = tf.data.Dataset.from_tensor_slices(
    ((X_test[:, 0], X_test[:, 1]), y_test)
).batch(1024).prefetch(tf.data.AUTOTUNE)

# =============================================================================
# 4. МОДЕЛЬ 1: ПРОСТАЯ ФАКТОРИЗАЦИЯ (DOT PRODUCT)
# =============================================================================

print("\n4. МОДЕЛЬ 1: ПРОСТАЯ ФАКТОРИЗАЦИЯ МАТРИЦЫ")
print("-" * 50)

n_latent_factors = 32
n_users = len(users)
n_movies = len(movies)

user_input = Input(shape=(1,), name='user_input', dtype='int32')
user_embedding = Embedding(n_users, n_latent_factors, name='user_embedding',
                          embeddings_regularizer=regularizers.l2(1e-6))(user_input)
user_bias = Embedding(n_users, 1, name='user_bias')(user_input)
user_vec = Flatten(name='FlattenUsers')(user_embedding)
user_bias = Flatten(name='FlattenUserBias')(user_bias)

movie_input = Input(shape=(1,), name='movie_input', dtype='int32')
movie_embedding = Embedding(n_movies, n_latent_factors, name='movie_embedding',
                           embeddings_regularizer=regularizers.l2(1e-6))(movie_input)
movie_bias = Embedding(n_movies, 1, name='movie_bias')(movie_input)
movie_vec = Flatten(name='FlattenMovies')(movie_embedding)
movie_bias = Flatten(name='FlattenMovieBias')(movie_bias)

sim = Dot(axes=1, name='Similarity-Dot-Product')([user_vec, movie_vec])
output = keras.layers.Add()([sim, user_bias, movie_bias])
output = Dense(1, activation='sigmoid', name='Output')(output)
output = keras.layers.Lambda(lambda x: x * 4 + 1)(output)  # Масштабируем [0, 1] → [1, 5]

model1 = Model([user_input, movie_input], output)
model1.compile(
    optimizer=AdamW(learning_rate=0.0001),
    loss='mse',
    metrics=['mae']
)

print("\nАрхитектура модели 1:")
model1.summary()

early_stopping = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
history1 = model1.fit(
    train_dataset,
    epochs=50,
    validation_data=test_dataset,
    callbacks=[early_stopping],
    verbose=1
)

# =============================================================================
# 5. МОДЕЛЬ 2: РАСШИРЕННАЯ НЕЙРОННАЯ СЕТЬ
# =============================================================================

print("\n5. МОДЕЛЬ 2: РАСШИРЕННАЯ НЕЙРОННАЯ СЕТЬ")
print("-" * 50)

user_input = Input(shape=(1,), name='user_input', dtype='int32')
user_embedding = Embedding(n_users, n_latent_factors, name='user_embedding',
                          embeddings_regularizer=regularizers.l2(1e-6))(user_input)
user_vec = Flatten(name='FlattenUsers')(user_embedding)
user_vec = Dropout(0.3)(user_vec)

movie_input = Input(shape=(1,), name='movie_input', dtype='int32')
movie_embedding = Embedding(n_movies, n_latent_factors, name='movie_embedding',
                           embeddings_regularizer=regularizers.l2(1e-6))(movie_input)
movie_vec = Flatten(name='FlattenMovies')(movie_embedding)
movie_vec = Dropout(0.3)(movie_vec)

sim = Dot(axes=1, name='Similarity-Dot-Product')([user_vec, movie_vec])

nn_inp = Dense(64, activation='relu', name='Dense1',
               kernel_regularizer=regularizers.l2(1e-6))(sim)
nn_inp = BatchNormalization()(nn_inp)
nn_inp = Dropout(0.4)(nn_inp)
nn_inp = Dense(32, activation='relu', name='Dense2',
               kernel_regularizer=regularizers.l2(1e-6))(nn_inp)
nn_inp = BatchNormalization()(nn_inp)
nn_inp = Dropout(0.4)(nn_inp)
nn_inp = Dense(16, activation='relu', name='Dense3',
               kernel_regularizer=regularizers.l2(1e-6))(nn_inp)
nn_inp = BatchNormalization()(nn_inp)
nn_inp = Dropout(0.4)(nn_inp)
output = Dense(1, activation='linear', name='Output')(nn_inp)
output = keras.layers.Lambda(lambda x: x * 4 + 1)(output)  # Масштабируем [0, 1] → [1, 5]

model2 = Model([user_input, movie_input], output)
model2.compile(
    optimizer=AdamW(learning_rate=0.0001),
    loss='mse',
    metrics=['mae']
)

print("\nАрхитектура модели 2:")
model2.summary()

history2 = model2.fit(
    train_dataset,
    epochs=50,
    validation_data=test_dataset,
    callbacks=[early_stopping],
    verbose=1
)

# =============================================================================
# 6. ОЦЕНКА ПРОИЗВОДИТЕЛЬНОСТИ МОДЕЛЕЙ
# =============================================================================

print("\n6. ОЦЕНКА ПРОИЗВОДИТЕЛЬНОСТИ МОДЕЛЕЙ")
print("-" * 50)

# Предсказания (уже в масштабе [1, 5])
pred1_train = model1.predict([X_train[:, 0], X_train[:, 1]], batch_size=1024)
pred1_test = model1.predict([X_test[:, 0], X_test[:, 1]], batch_size=1024)
pred2_train = model2.predict([X_train[:, 0], X_train[:, 1]], batch_size=1024)
pred2_test = model2.predict([X_test[:, 0], X_test[:, 1]], batch_size=1024)

# Истинные рейтинги (денормализуем для метрик)
y_train_denorm = y_train * (max_rating - min_rating) + min_rating
y_test_denorm = y_test * (max_rating - min_rating) + min_rating

def calculate_metrics(y_true, y_pred, model_name, dataset_name):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    print(f"{model_name} - {dataset_name}:")
    print(f"  MSE: {mse:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  MAE: {mae:.4f}")
    return mse, rmse, mae

print("Результаты на обучающей выборке:")
calculate_metrics(y_train_denorm, pred1_train.flatten(), "Модель 1", "Train")
calculate_metrics(y_train_denorm, pred2_train.flatten(), "Модель 2", "Train")

print("\nРезультаты на тестовой выборке:")
calculate_metrics(y_test_denorm, pred1_test.flatten(), "Модель 1", "Test")
calculate_metrics(y_test_denorm, pred2_test.flatten(), "Модель 2", "Test")

# =============================================================================
# 7. ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ ОБУЧЕНИЯ
# =============================================================================

print("\n7. ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ ОБУЧЕНИЯ")
print("-" * 50)

plt.figure(figsize=(15, 5))
plt.subplot(1, 2, 1)
plt.plot(history1.history['loss'], 'g-', label='Train')
plt.plot(history1.history['val_loss'], 'b-', label='Validation')
plt.title('Модель 1: Потери при обучении')
plt.ylabel('Loss (MSE)')
plt.xlabel('Epoch')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history2.history['loss'], 'g-', label='Train')
plt.plot(history2.history['val_loss'], 'b-', label='Validation')
plt.title('Модель 2: Потери при обучении')
plt.ylabel('Loss (MSE)')
plt.xlabel('Epoch')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('model_loss.png')
plt.close()

plt.figure(figsize=(8, 6))
plt.scatter(y_test_denorm, pred1_test, alpha=0.5, label='Модель 1', s=10)
plt.scatter(y_test_denorm, pred2_test, alpha=0.5, label='Модель 2', s=10)
plt.plot([1, 5], [1, 5], 'r--', label='Идеальное предсказание')
plt.xlabel('Реальные рейтинги')
plt.ylabel('Предсказанные рейтинги')
plt.title('Сравнение предсказаний моделей')
plt.legend()
plt.grid(True)
plt.savefig('predictions_scatter.png')
plt.close()

# =============================================================================
# 8. ДЕМОНСТРАЦИЯ РАБОТЫ СИСТЕМЫ
# =============================================================================

print("\n8. ДЕМОНСТРАЦИЯ РАБОТЫ РЕКОМЕНДАТЕЛЬНОЙ СИСТЕМЫ")
print("-" * 50)

def get_user_recommendations(user_id, model, n_recommendations=5):
    if user_id not in userid2idx:
        print(f"Пользователь {user_id} не найден в данных")
        return []
    
    user_idx = userid2idx[user_id]
    user_movies = df_mapped[df_mapped['userId'] == user_idx]['movieId'].values
    all_movies = np.arange(n_movies)
    unseen_movies = np.setdiff1d(all_movies, user_movies)
    
    if len(unseen_movies) == 0:
        print(f"Пользователь {user_id} уже оценил все фильмы")
        return []
    
    user_array = np.full(len(unseen_movies), user_idx)
    predictions = model.predict([user_array, unseen_movies], batch_size=1024, verbose=0)
    
    movie_ratings = list(zip(unseen_movies, predictions.flatten()))
    movie_ratings.sort(key=lambda x: x[1], reverse=True)
    
    recommendations = []
    for movie_idx, rating in movie_ratings[:n_recommendations]:
        original_movie_id = [k for k, v in movieid2idx.items() if v == movie_idx][0]
        movie_title = movie_titles[movie_titles['movieId'] == original_movie_id]['title'].values
        movie_title = movie_title[0] if len(movie_title) > 0 else "Unknown"
        recommendations.append((original_movie_id, movie_title, rating))
    
    return recommendations

sample_users = list(users)[:3]
for model, model_name in [(model1, "Модель 1"), (model2, "Модель 2")]:
    print(f"\nРекомендации от {model_name}:")
    for user in sample_users:
        recs = get_user_recommendations(user, model, 3)
        print(f"Пользователь {user}:")
        for movie_id, title, rating in recs:
            print(f"  Фильм {movie_id} ({title}): предсказанный рейтинг {rating:.2f}")
        print()

# =============================================================================
# 9. ОБЪЯСНЕНИЕ СЛОЕВ И АРХИТЕКТУРЫ
# =============================================================================

print("\n9. ОБЪЯСНЕНИЕ АРХИТЕКТУРЫ И СЛОЕВ")
print("-" * 50)

print("""
МОДЕЛЬ 1 - ПРОСТАЯ ФАКТОРИЗАЦИЯ МАТРИЦЫ:
1. Input: Принимает индексы пользователей и фильмов.
2. Embedding: Преобразует индексы в векторы размерности 32 с L2-регуляризацией. Bias-векторы учитывают базовые предпочтения.
3. Flatten: Преобразует 2D-тензоры в 1D-векторы.
4. Dot: Вычисляет скалярное произведение для предсказания.
5. Add: Суммирует скалярное произведение и bias-векторы.
6. Dense (sigmoid): Преобразует выход в [0, 1].
7. Lambda: Масштабирует выход в [1, 5].

МОДЕЛЬ 2 - РАСШИРЕННАЯ НЕЙРОННАЯ СЕТЬ:
1-3. Аналогично модели 1 (Input, Embedding с L2, Flatten).
4. Dropout (0.3): Обнуляет 30% нейронов для регуляризации.
5. Dot: Вычисляет скалярное произведение.
6. Dense (64, ReLU) + BatchNormalization: Полносвязный слой с нормализацией и L2.
7. Dropout (0.4): Дополнительная регуляризация.
8. Dense (32, ReLU) + BatchNormalization: Второй полносвязный слой.
9. Dense (16, ReLU) + BatchNormalization: Третий полносвязный слой.
10. Dense (1, linear): Выходной слой.
11. Lambda: Масштабирует выход в [1, 5].
""")

# =============================================================================
# 10. ЭКСПЕРИМЕНТЫ С ПАРАМЕТРАМИ
# =============================================================================

print("\n10. ЭКСПЕРИМЕНТЫ С ПАРАМЕТРАМИ")
print("-" * 50)

latent_factors_list = [16, 32, 48]
results = []

for n_latent in latent_factors_list:
    print(f"\nЭксперимент с n_latent_factors={n_latent}")
    
    user_input = Input(shape=(1,), dtype='int32')
    user_embedding = Embedding(n_users, n_latent, embeddings_regularizer=regularizers.l2(1e-6))(user_input)
    user_bias = Embedding(n_users, 1)(user_input)
    user_vec = Flatten()(user_embedding)
    user_bias = Flatten()(user_bias)
    
    movie_input = Input(shape=(1,), dtype='int32')
    movie_embedding = Embedding(n_movies, n_latent, embeddings_regularizer=regularizers.l2(1e-6))(movie_input)
    movie_bias = Embedding(n_movies, 1)(movie_input)
    movie_vec = Flatten()(movie_embedding)
    movie_bias = Flatten()(movie_bias)
    
    sim = Dot(axes=1)([user_vec, movie_vec])
    output = keras.layers.Add()([sim, user_bias, movie_bias])
    output = Dense(1, activation='sigmoid')(output)
    output = keras.layers.Lambda(lambda x: x * 4 + 1)(output)
    
    model_exp = Model([user_input, movie_input], output)
    model_exp.compile(optimizer=AdamW(learning_rate=0.0001), loss='mse', metrics=['mae'])
    
    history_exp = model_exp.fit(
        train_dataset,
        epochs=50,
        validation_data=test_dataset,
        callbacks=[EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)],
        verbose=0
    )
    
    pred_test = model_exp.predict([X_test[:, 0], X_test[:, 1]], batch_size=1024)
    mse, rmse, mae = calculate_metrics(y_test_denorm, pred_test.flatten(), f"Модель 1 (n_latent={n_latent})", "Test")
    results.append({'n_latent': n_latent, 'MSE': mse, 'RMSE': rmse, 'MAE': mae})

print("\nРезультаты экспериментов:")
results_df = pd.DataFrame(results)
print(results_df)

# =============================================================================
# 11. ВЫВОДЫ И РЕКОМЕНДАЦИИ
# =============================================================================

print("\n11. ВЫВОДЫ И РЕКОМЕНДАЦИИ")
print("-" * 50)

print("""
РЕЗУЛЬТАТЫ:
1. Созданы две рекомендательные системы на подмножестве Netflix Prize (100,000 пользователей, ~80,000 обучающих записей).
2. Сохранено разнообразие пользователей с помощью стратифицированной выборки.
3. Добавлена нормализация рейтингов и масштабирование выхода для корректных предсказаний.
4. Проведены эксперименты с n_latent_factors (16, 32, 48).
5. Даны объяснения слоев и оптимизаций (нормализация, регуляризация, tf.data).

РЕКОМЕНДАЦИИ ПО УЛУЧШЕНИЮ:
1. Добавить метаданные фильмов (жанры, год) для улучшения рекомендаций.
2. Использовать гибридные модели, такие как NeuMF, для захвата нелинейных зависимостей.
3. Применить метрики ранжирования (Precision@K, NDCG) для оценки качества рекомендаций.
4. Увеличить размер выборки, если позволяет оборудование, для улучшения обобщения.
""")

print(f"\n{'='*60}")
print("ЛАБОРАТОРНАЯ РАБОТА УСПЕШНО ЗАВЕРШЕНА!")
print("=" * 60)