from base64 import b64encode
from io import BytesIO
from pathlib import Path

import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
LABELS = ["A", "B", "C"]


def prepare_data():
    students = pd.read_csv(BASE_DIR.parent / "student_data.csv")
    students = students.drop_duplicates().dropna(subset=["exam_score"])
    target = pd.cut(
        students["exam_score"], [-float("inf"), 65, 80, float("inf")], labels=LABELS
    )
    features = students.drop(columns=["student_id", "exam_score"])
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42, stratify=target
    )

    numbers = x_train.select_dtypes(include="number").columns
    categories = x_train.columns.difference(numbers)
    preprocessing = ColumnTransformer([
        ("numbers", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numbers),
        ("categories", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        ), categories),
    ])

    # Медианы, масштабы и список категорий вычисляем по обучающей выборке.
    x_train_ready = preprocessing.fit_transform(x_train)
    x_test_ready = preprocessing.transform(x_test)
    return x_train_ready, x_test_ready, y_train, y_test


def main():
    x_train, x_test, y_train, y_test = prepare_data()
    counts = pd.DataFrame({
        "Обучение": y_train.value_counts().reindex(LABELS),
        "Тест": y_test.value_counts().reindex(LABELS),
    }).rename_axis("Категория")

    models = {
        "Самый частый класс": DummyClassifier(strategy="most_frequent"),
        "Сеть без скрытых слоёв": make_network(()),
        "Сеть со слоями 16 и 8": make_network((16, 8)),
    }
    scores = []
    matrices = []
    figure = Figure(figsize=(8, 4), layout="constrained")
    FigureCanvasAgg(figure)
    ax = figure.subplots()

    for name, model in models.items():
        model.fit(x_train, y_train)
        prediction = model.predict(x_test)
        scores.append({
            "Модель": name,
            "Accuracy": accuracy_score(y_test, prediction),
            "F1 macro": f1_score(y_test, prediction, labels=LABELS, average="macro"),
        })
        if isinstance(model, MLPClassifier):
            matrix = pd.DataFrame(
                confusion_matrix(y_test, prediction, labels=LABELS),
                index=pd.Index(LABELS, name="Факт"),
                columns=pd.Index(LABELS, name="Прогноз"),
            )
            matrices.extend([f"<h3>{name}</h3>", matrix.to_html()])
            epochs = range(1, model.n_iter_ + 1)
            ax.plot(epochs, model.validation_scores_, label=name)

    ax.set(xlabel="Эпоха", ylabel="Точность на валидации")
    ax.legend()
    ax.grid(alpha=0.25)
    with BytesIO() as plot:
        figure.savefig(plot, format="png", dpi=110)
        image = b64encode(plot.getvalue()).decode("ascii")

    summary = pd.DataFrame(scores).set_index("Модель")
    best = summary["F1 macro"].idxmax()
    report = [
        """<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Задание 3. Нейронные сети</title>
<style>
body { font: 16px/1.5 system-ui, sans-serif; max-width: 900px; margin: 2rem auto; padding: 0 1rem; }
table { border-collapse: collapse; }
th, td { border: 1px solid #ccc; padding: .35rem .6rem; }
img { max-width: 100%; height: auto; }
</style>
</head>
<body>""",
        "<h1>Задание 3. Классификация студентов нейросетью</h1>",
        "<p>A — до 65 включительно, B — больше 65 и до 80 включительно, C — больше 80.</p>",
        f"<p>Обучение — {len(x_train)} строк, тест — {len(x_test)}. "
        f"После предобработки получилось {x_train.shape[1]} признака.</p>",
        counts.to_html(),
        "<h2>Сравнение на тестовой выборке</h2>",
        "<p>Accuracy — доля верных ответов. F1 macro даёт одинаковый вес каждой категории.</p>",
        summary.to_html(float_format="{:.3f}".format),
        f"<p>Лучший результат по F1 macro показала модель «{best}» "
        f"({summary.loc[best, 'F1 macro']:.3f}).</p>",
        "<h2>Матрицы ошибок</h2>",
        *matrices,
        "<h2>Точность во время обучения</h2>",
        "<p>Для ранней остановки выделено 20% обучающей выборки. "
        "Тестовая выборка используется для итогового сравнения.</p>",
        f'<img src="data:image/png;base64,{image}" alt="Точность двух сетей на валидации по эпохам">',
        "</body></html>",
    ]
    result_file = BASE_DIR / "results.html"
    result_file.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(summary.round(3).to_string())
    print(f"Отчёт сохранён в {result_file}")


def make_network(hidden_layers):
    return MLPClassifier(
        hidden_layer_sizes=hidden_layers,
        activation="relu",
        learning_rate_init=0.003,
        early_stopping=True,
        validation_fraction=0.2,
        n_iter_no_change=35,
        max_iter=500,
        random_state=42,
    )


if __name__ == "__main__":
    main()
