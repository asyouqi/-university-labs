import os
import random
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import ttk, messagebox
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, ConfusionMatrixDisplay
from sklearn.inspection import permutation_importance

warnings.filterwarnings('ignore')

RANDOM_STATE = 42
random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

print('1. паспорт проекта')

print('название: классификация пользовательских оценок фильмов')
print('цель: предсказать, понравится ли пользователю фильм')
print('датасет: MovieLens')
print('тип задачи: бинарная классификация')
print('признаки: жанры и год выпуска фильма')
print('целевая переменная: понравился фильм или нет')
print('модели: логистическая регрессия и случайный лес')

print('\n2. загрузка данных')

ratings_path = None
movies_path = None

for root, dirs, files in os.walk('.'):
    if 'ratings.csv' in files and 'movies.csv' in files:
        ratings_path = os.path.join(root, 'ratings.csv')
        movies_path = os.path.join(root, 'movies.csv')
        break

if ratings_path is None:
    raise FileNotFoundError('не найдены ratings.csv и movies.csv')

ratings = pd.read_csv(ratings_path)
movies = pd.read_csv(movies_path)

print('таблица оценок:')
print(ratings.head())

print('таблица фильмов:')
print(movies.head())

print('\n3. анализ данных')

print('информация об оценках:')
ratings.info()

print('\nинформация о фильмах:')
movies.info()

print('\nпропущенные значения:')
print(ratings.isnull().sum())
print(movies.isnull().sum())

print('\nколичество дубликатов:')
print('оценки:', ratings.duplicated().sum())
print('фильмы:', movies.duplicated().sum())

print('\nколичество пользователей:', ratings['userId'].nunique())
print('количество фильмов:', movies['movieId'].nunique())
print('количество оценок:', len(ratings))

plt.figure(figsize=(7, 4))
ratings['rating'].value_counts().sort_index().plot(kind='bar')
plt.title('распределение оценок')
plt.xlabel('оценка')
plt.ylabel('количество')
plt.show()

plt.figure(figsize=(7, 4))
ratings.groupby('userId').size().hist(bins=30)
plt.title('количество оценок пользователей')
plt.xlabel('количество оценок')
plt.ylabel('количество пользователей')
plt.show()

plt.figure(figsize=(7, 4))
ratings.groupby('movieId').size().hist(bins=30)
plt.title('количество оценок фильмов')
plt.xlabel('количество оценок')
plt.ylabel('количество фильмов')
plt.show()

print('\n4. подготовка данных')

data = ratings.merge(movies, on='movieId', how='inner')

data['year'] = data['title'].str.extract(r'\((\d{4})\)').astype(float)

data['target'] = (data['rating'] >= 4).astype(int)

genres = data['genres'].fillna('').str.get_dummies(sep='|')

if '(no genres listed)' in genres.columns:
    genres = genres.drop(columns='(no genres listed)')

X = pd.concat([data[['year']], genres], axis=1)
y = data['target']

groups = data['userId']

print('размер данных:', X.shape)
print('\nраспределение классов:')
print(y.value_counts())
print('\nдоля классов:')
print(y.value_counts(normalize=True))

print('\n5. разделение на выборки')

split1 = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
dev_idx, test_idx = next(split1.split(X, y, groups))

X_dev = X.iloc[dev_idx]
X_test = X.iloc[test_idx]
y_dev = y.iloc[dev_idx]
y_test = y.iloc[test_idx]

groups_dev = groups.iloc[dev_idx]

split2 = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=RANDOM_STATE)
train_idx, val_idx = next(split2.split(X_dev, y_dev, groups_dev))

X_train = X_dev.iloc[train_idx]
X_val = X_dev.iloc[val_idx]
y_train = y_dev.iloc[train_idx]
y_val = y_dev.iloc[val_idx]

print('обучающая выборка:', X_train.shape)
print('валидационная выборка:', X_val.shape)
print('тестовая выборка:', X_test.shape)

print('пересечение пользователей:')
print('train и validation:', len(set(groups.iloc[dev_idx].iloc[train_idx]) & set(groups.iloc[dev_idx].iloc[val_idx])))
print('train и test:', len(set(groups.iloc[dev_idx].iloc[train_idx]) & set(groups.iloc[test_idx])))
print('validation и test:', len(set(groups.iloc[dev_idx].iloc[val_idx]) & set(groups.iloc[test_idx])))

print('\n6. создание моделей')

def create_logistic():
    return Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('model', LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))
    ])

def create_forest(max_depth=None, class_weight=None):
    return Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('model', RandomForestClassifier(
            n_estimators=150,
            max_depth=max_depth,
            class_weight=class_weight,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ])

def evaluate_model(model, X_train, y_train, X_val, y_val):
    model.fit(X_train, y_train)
    pred = model.predict(X_val)
    proba = model.predict_proba(X_val)[:, 1]

    return {
        'accuracy': accuracy_score(y_val, pred),
        'precision': precision_score(y_val, pred, zero_division=0),
        'recall': recall_score(y_val, pred, zero_division=0),
        'f1': f1_score(y_val, pred, zero_division=0),
        'roc_auc': roc_auc_score(y_val, proba)
    }

results = []
models = {}

models['логистическая регрессия'] = create_logistic()
models['случайный лес'] = create_forest()

for name, model in models.items():
    metrics = evaluate_model(model, X_train, y_train, X_val, y_val)
    results.append({'модель': name, **metrics})

comparison = pd.DataFrame(results)
print(comparison)

print('\n7. контролируемый эксперимент №1: глубина дерева')

depth_results = []

for depth in [3, 6, 10, None]:
    model = create_forest(max_depth=depth)
    metrics = evaluate_model(model, X_train, y_train, X_val, y_val)

    depth_results.append({
        'глубина': depth,
        **metrics
    })

depth_results = pd.DataFrame(depth_results)
print(depth_results)

plt.figure(figsize=(7, 4))
plt.bar(
    ['3', '6', '10', 'без ограничения'],
    depth_results['f1']
)
plt.title('влияние глубины дерева на f1')
plt.xlabel('глубина дерева')
plt.ylabel('f1')
plt.show()

print('\n8. контролируемый эксперимент №2: набор признаков')

feature_results = []

feature_sets = {
    'жанры и год': X.columns.tolist(),
    'только жанры': genres.columns.tolist()
}

for name, columns in feature_sets.items():
    model = create_forest()
    metrics = evaluate_model(
        model,
        X_train[columns],
        y_train,
        X_val[columns],
        y_val
    )

    feature_results.append({
        'набор признаков': name,
        **metrics
    })

feature_results = pd.DataFrame(feature_results)
print(feature_results)

print('\n9. контролируемый эксперимент №3: балансировка классов')

balance_results = []

for weight in [None, 'balanced']:
    model = create_forest(class_weight=weight)
    metrics = evaluate_model(model, X_train, y_train, X_val, y_val)

    balance_results.append({
        'балансировка': str(weight),
        **metrics
    })

balance_results = pd.DataFrame(balance_results)
print(balance_results)

print('\n10. выбор лучшей модели')

candidates = {}

candidates['логистическая регрессия'] = create_logistic()
candidates['случайный лес'] = create_forest()

for depth in [3, 6, 10, None]:
    candidates[f'случайный лес depth={depth}'] = create_forest(max_depth=depth)

candidates['случайный лес balanced'] = create_forest(class_weight='balanced')

candidate_results = []

for name, model in candidates.items():
    metrics = evaluate_model(model, X_train, y_train, X_val, y_val)
    candidate_results.append({
        'модель': name,
        **metrics
    })

candidate_results = pd.DataFrame(candidate_results)
print(candidate_results.sort_values('f1', ascending=False))

best_name = candidate_results.sort_values('f1', ascending=False).iloc[0]['модель']
best_model = candidates[best_name]

print('\nлучшая модель:', best_name)

print('\n11. финальная оценка на тестовой выборке')

best_model.fit(X_dev, y_dev)

test_pred = best_model.predict(X_test)
test_proba = best_model.predict_proba(X_test)[:, 1]

print('accuracy:', accuracy_score(y_test, test_pred))
print('precision:', precision_score(y_test, test_pred, zero_division=0))
print('recall:', recall_score(y_test, test_pred, zero_division=0))
print('f1:', f1_score(y_test, test_pred, zero_division=0))
print('roc_auc:', roc_auc_score(y_test, test_proba))

print('\nотчёт классификации:')
print(classification_report(y_test, test_pred, zero_division=0))

ConfusionMatrixDisplay.from_predictions(y_test, test_pred)
plt.title('матрица ошибок')
plt.show()

print('\n12. анализ ошибок')

errors = data.loc[X_test.index, ['userId', 'movieId', 'title', 'rating']].copy()
errors['реальный класс'] = y_test
errors['предсказанный класс'] = test_pred
errors['вероятность положительного класса'] = test_proba

errors = errors[errors['реальный класс'] != errors['предсказанный класс']]

print('количество ошибок:', len(errors))
print(errors.head(10))

print('\nпримеры сложных случаев:')
print(
    errors.sort_values(
        'вероятность положительного класса',
        ascending=False
    ).head(5)
)

print('\n13. интерпретация модели')

importance = permutation_importance(
    best_model,
    X_val,
    y_val,
    n_repeats=5,
    random_state=RANDOM_STATE,
    scoring='f1'
)

importance_df = pd.DataFrame({
    'признак': X.columns,
    'важность': importance.importances_mean
}).sort_values('важность', ascending=False)

print(importance_df.head(10))

plt.figure(figsize=(9, 5))
top_features = importance_df.head(10).sort_values('важность')
plt.barh(top_features['признак'], top_features['важность'])
plt.title('важность признаков')
plt.xlabel('снижение f1')
plt.show()

print('\n14. функция предсказания')

def predict_movie(year=None, selected_genres=None):
    if year is not None:
        try:
            year = float(year)
        except (ValueError, TypeError):
            raise ValueError('год должен быть числом')

        if not 1880 <= year <= 2035:
            raise ValueError('год должен быть от 1880 до 2035')

    selected_genres = selected_genres or []

    row = pd.DataFrame(0, index=[0], columns=X.columns)
    row['year'] = year

    for genre in selected_genres:
        if genre in row.columns:
            row[genre] = 1

    prediction = best_model.predict(row)[0]
    probability = best_model.predict_proba(row)[0][1]

    if prediction == 1:
        result = 'фильм скорее понравится'
    else:
        result = 'фильм скорее не понравится'

    return {
        'результат': result,
        'вероятность положительной оценки': round(probability, 3)
    }

print(predict_movie(2020, ['Comedy', 'Adventure']))

print('\n15. интерактивный интерфейс')

def launch_interface():
    window = tk.Tk()
    window.title("Классификация оценок фильмов")
    window.geometry("400x500")

    tk.Label(window, text="Год выпуска фильма").pack(pady=5)

    year_var = tk.IntVar(value=2020)
    year_scale = tk.Scale(
        window, from_=1880, to=2035,
        orient=tk.HORIZONTAL, variable=year_var
    )
    year_scale.pack(fill="x", padx=20)

    tk.Label(window, text="Выберите жанры").pack(pady=5)

    genre_list = tk.Listbox(
        window, selectmode=tk.MULTIPLE,
        height=12, exportselection=False
    )
    for genre in genres:
        genre_list.insert(tk.END, genre)
    genre_list.pack(fill="both", padx=20)

    result_label = tk.Label(
        window, text="Результат появится здесь",
        wraplength=350
    )
    result_label.pack(pady=15)

    def predict():
        selected = [
            genre_list.get(i)
            for i in genre_list.curselection()
        ]
        result = predict_movie(
            year=year_var.get(),
            selected_genres=selected
        )
        result_label.config(text=str(result))

    tk.Button(
        window, text="Предсказать",
        command=predict
    ).pack(pady=10)

    window.mainloop()

launch_interface()

print('\n16. тестирование системы')

test_cases = [
    ('обычный фильм', 2020, ['Comedy']),
    ('драма', 2010, ['Drama']),
    ('боевик', 2000, ['Action']),
    ('фантастика', 2015, ['Sci-Fi']),
    ('комедия и романтика', 2018, ['Comedy', 'Romance']),
    ('несколько жанров', 1999, ['Action', 'Adventure', 'Fantasy']),
    ('без жанров', 2020, []),
    ('без указанного года', None, ['Drama']),
    ('неправильный год', 'abc', ['Comedy']),
    ('год вне диапазона', 1800, ['Action'])
]

for name, year, selected_genres in test_cases:
    try:
        result = predict_movie(year, selected_genres)
        print(name, '-', result['результат'], '-', result['вероятность положительной оценки'])
    except ValueError as e:
        print(name, '-', 'ошибка обработана:', e)

print('\n17. дополнительное исследование')

noise_results = []

for noise in [0, 0.05, 0.1, 0.2]:
    X_noisy = X_val.copy()

    if noise > 0:
        rng = np.random.default_rng(RANDOM_STATE)
        mask = rng.random(X_noisy.shape) < noise
        noise_values = rng.normal(0, 1, X_noisy.shape)
        X_noisy = X_noisy + mask * noise_values

    pred = best_model.predict(X_noisy)

    noise_results.append({
        'уровень шума': noise,
        'accuracy': accuracy_score(y_val, pred),
        'f1': f1_score(y_val, pred, zero_division=0)
    })

noise_results = pd.DataFrame(noise_results)
print(noise_results)

plt.figure(figsize=(7, 4))
plt.plot(noise_results['уровень шума'], noise_results['f1'], marker='o')
plt.title('влияние шума на качество модели')
plt.xlabel('уровень шума')
plt.ylabel('f1')
plt.show()

print('\n18. независимая проверка')

extra_model = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('model', ExtraTreesClassifier(
        n_estimators=150,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ))
])

extra_model.fit(X_train, y_train)
extra_pred = extra_model.predict(X_val)

print('extra trees accuracy:', accuracy_score(y_val, extra_pred))
print('extra trees f1:', f1_score(y_val, extra_pred, zero_division=0))

print('\n19. сохранение модели')

joblib.dump(best_model, 'movie_classifier.pkl')

metadata = {
    'model_name': best_name,
    'features': X.columns.tolist(),
    'genres': genres.columns.tolist()
}

joblib.dump(metadata, 'movie_classifier_metadata.pkl')

loaded_model = joblib.load('movie_classifier.pkl')
loaded_metadata = joblib.load('movie_classifier_metadata.pkl')

print('модель сохранена')
print('модель загружена')
print('название модели:', loaded_metadata['model_name'])

print('\nпроверка загруженной модели:')
print(loaded_model.predict(X_val.head(5)))