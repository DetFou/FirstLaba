from base64 import b64encode
from io import BytesIO
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, adjusted_rand_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
LABELS = ["A", "B", "C"]


def prepare_features(data):
    numbers = data.select_dtypes(include="number").columns
    categories = data.columns.difference(numbers)
    return ColumnTransformer([
        ("numbers", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numbers),
        ("categories", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        ), categories),
    ])


def classify(features, target):
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42, stratify=target
    )

    models = {
        "Логистическая регрессия": LogisticRegression(max_iter=1000),
        "Случайный лес": RandomForestClassifier(n_estimators=100, random_state=42),
    }
    scores = []
    matrices = []
    for name, classifier in models.items():
        model = make_pipeline(prepare_features(x_train), classifier)
        model.fit(x_train, y_train)
        prediction = model.predict(x_test)
        scores.append({
            "Метод": name,
            "Accuracy": accuracy_score(y_test, prediction),
            "F1 macro": f1_score(y_test, prediction, labels=LABELS, average="macro"),
        })
        matrix = pd.DataFrame(
            confusion_matrix(y_test, prediction, labels=LABELS),
            index=pd.Index(LABELS, name="Факт"),
            columns=pd.Index(LABELS, name="Прогноз"),
        )
        matrices.extend([f"<h3>{name}</h3>", matrix.to_html()])

    summary = pd.DataFrame(scores).set_index("Метод")
    best = summary["F1 macro"].idxmax()
    return [
        "<h2>1. Классификация</h2>",
        f"<p>Обучающая выборка — {len(x_train)} студентов, тестовая — {len(x_test)}. "
        "Доли категорий сохранены при разбиении. F1 macro даёт одинаковый вес каждой категории.</p>",
        summary.round(3).to_html(),
        *matrices,
        f"<p>На этой тестовой выборке лучший результат по F1 macro показал метод «{best}».</p>",
    ]


def cluster(features, target):
    data = prepare_features(features).fit_transform(features)
    points = PCA(n_components=2).fit_transform(data)
    methods = {
        "K-means (3 кластера)": KMeans(n_clusters=3, n_init=10, random_state=42),
        "DBSCAN (eps=2.8, min_samples=10)": DBSCAN(eps=2.8, min_samples=10),
    }
    report = [
        "<h2>2. Кластеризация</h2>",
        "<p>Кластеры построены по признакам студентов. Фактические категории использованы "
        "после обучения для сравнения. ARI около нуля означает слабое совпадение, "
        "а 1 — полное совпадение разбиений. Для DBSCAN показатель включает шум как отдельную группу.</p>",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    scores = {}
    for ax, (name, method) in zip(axes, methods.items()):
        labels = method.fit_predict(data)
        scores[name] = adjusted_rand_score(target, labels)
        noise = int((labels == -1).sum())
        counts = pd.crosstab(pd.Index(labels, name="Кластер"), target, margins=True)
        counts = counts.rename(index={-1: "Шум"}, columns={"All": "Всего"})
        counts = counts.rename(index={"All": "Всего"})
        report.extend([
            f"<h3>{name}</h3>",
            f"<p>Кластеров: {len(set(labels) - {-1})}. Точек шума: {noise}. ARI: {scores[name]:.3f}.</p>",
            counts.to_html(),
        ])
        for label in sorted(set(labels)):
            selected = labels == label
            legend = "Шум" if label == -1 else f"Кластер {label}"
            ax.scatter(points[selected, 0], points[selected, 1], s=10, alpha=0.5, label=legend)
        ax.set(title=name, xlabel="Первая компонента PCA", ylabel="Вторая компонента PCA")
        ax.legend()

    fig.tight_layout()
    with BytesIO() as plot:
        fig.savefig(plot, format="png", dpi=110)
        image = b64encode(plot.getvalue()).decode("ascii")
    plt.close(fig)
    best = max(scores, key=scores.get)
    report.extend([
        "<p>PCA использована для рисунка. Оба алгоритма работают со всеми подготовленными признаками.</p>",
        f'<img src="data:image/png;base64,{image}" alt="Кластеры на плоскости PCA">',
        f"<p>По ARI ближе к категориям метод «{best}» ({scores[best]:.3f}). "
        "Таблицы показывают, как категории A, B и C распределились внутри каждого кластера.</p>",
    ])
    return report


def main():
    students = pd.read_csv(BASE_DIR.parent / "student_data.csv")
    students = students.drop_duplicates().dropna(subset=["exam_score"]).reset_index(drop=True)
    target = pd.cut(students["exam_score"], [-float("inf"), 65, 80, float("inf")], labels=LABELS)
    features = students.drop(columns=["student_id", "exam_score"])

    report = [
        """<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Классификация и кластеризация студентов</title>
<style>
body { font: 16px/1.5 system-ui, sans-serif; max-width: 1000px; margin: 2rem auto; padding: 0 1rem; }
img { max-width: 100%; height: auto; }
table { border-collapse: collapse; }
th, td { border: 1px solid #ccc; padding: .35rem .6rem; }
</style>
</head>
<body>""",
        "<h1>Часть 2. Классификация и кластеризация студентов</h1>",
        "<p>A — до 65 включительно, B — больше 65 и до 80 включительно, C — больше 80.</p>",
        "<p>Число студентов по категориям</p>",
        target.value_counts().sort_index().rename("Студентов").to_frame().to_html(),
        "<p>В качестве признаков взяты данные об образе жизни и другие поля CSV. "
        "Экзаменационный балл и идентификатор исключены. Числа масштабированы, "
        "текстовые признаки закодированы с помощью one-hot.</p>",
        *classify(features, target),
        *cluster(features, target),
        "</body></html>",
    ]
    result_file = BASE_DIR / "results.html"
    result_file.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Отчёт сохранён в {result_file}")


if __name__ == "__main__":
    main()
