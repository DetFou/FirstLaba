from base64 import b64encode
from io import BytesIO
from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR.parent / "student_data.csv"
RESULT_FILE = BASE_DIR / "results.html"


def table(data):
    return data.to_frame().to_html() if isinstance(data, pd.Series) else data.to_html()


def score_category(scores):
    return pd.cut(scores, bins=[-float("inf"), 65, 80, float("inf")],
                  labels=["A", "B", "C"])


def compare_groups(data, column):
    scores = data.groupby(column)["exam_score"].agg(["size", "mean"])
    shares = pd.crosstab(data[column], data["category"], normalize="index") * 100
    shares = shares.rename(columns={"A": "A, %", "B": "B, %", "C": "C, %"})
    return scores.rename(columns={"size": "Студентов", "mean": "Средний балл"}).join(shares).round(2)


def main():
    df = pd.read_csv(DATA_FILE)
    report = [
        "<h1>Лабораторная работа №1. Успеваемость студентов</h1>",
        "<h2>Исходные данные</h2>",
        '<p><a href="https://github.com/RFUNN/Lab/blob/main/student_data.csv">Источник данных</a></p>',
        f"<p>Строк: {len(df)}, столбцов: {len(df.columns)}. "
        f"Полных дубликатов: {df.duplicated().sum()}.</p>",
    ]

    missing = df.isna().sum()
    missing = missing[missing > 0]
    report.append("<h3>Пропуски</h3>")
    report.append(table(missing.rename("Количество")) if not missing.empty else "<p>Пропусков нет.</p>")

    df = df.drop_duplicates().dropna(subset=["exam_score"]).copy()
    df["category"] = score_category(df["exam_score"])
    report.extend([
        "<h2>1. Категории баллов</h2>",
        "<p>A — до 65 включительно, B — больше 65 и до 80 включительно, C — больше 80.</p>",
        table(df["category"].value_counts().sort_index().rename("Студентов")),
    ])

    features = {
        "study_hours_per_day": "Часы учёбы в день",
        "social_media_hours": "Часы в соцсетях",
        "attendance_percentage": "Посещаемость, %",
        "exercise_frequency": "Частота упражнений",
    }

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, (column, label) in zip(axes.flat, features.items()):
        ax.scatter(df[column], df["exam_score"], s=10, alpha=0.25)
        ax.set(xlabel=label, ylabel="Балл за экзамен")
    plt.tight_layout()
    with BytesIO() as plot:
        fig.savefig(plot, format="png", dpi=110)
        image = b64encode(plot.getvalue()).decode("ascii")
    plt.close(fig)
    report.extend([
        "<h2>2. Анализ данных</h2>",
        "<p>Посещаемость и частота упражнений записаны в разных столбцах, поэтому в отчёте есть оба показателя.</p>",
        f'<img src="data:image/png;base64,{image}" alt="Связь четырёх признаков с экзаменационным баллом">',
    ])

    correlations = df[list(features)].corrwith(df["exam_score"])
    report.append(table(correlations.rename(index=features).round(2).rename("Корреляция с баллом")))
    report.append("<h3>Средние значения по категориям</h3>")
    means = df.groupby("category", observed=True)[list(features)].mean().rename(columns=features)
    report.append(table(means.round(2)))

    report.append("<h3>Подработка</h3>")
    report.append(table(compare_groups(df, "part_time_job")))
    report.append("<h3>Сравнение девушек и юношей</h3>")
    gender_comparison = df[df["gender"].isin(["Female", "Male"])]
    report.append(table(compare_groups(gender_comparison, "gender")))

    report.extend([
        "<h3>Выводы</h3>",
        "<p>Среди рассмотренных числовых признаков часы учёбы сильнее всего связаны с баллом. "
        "В категории C в среднем больше времени уходит на учёбу и меньше на соцсети, чем в A.</p>",
        "<p>Посещаемость и упражнения слабо связаны с баллом. У студентов с подработкой "
        "средний балл немного ниже. У девушек средний балл немного выше, чем у юношей.</p>",
        "<p>Эти наблюдения описывают выборку. Для выводов о причинах различий нужны дополнительные данные.</p>",
    ])

    X = df.drop(columns=["student_id", "exam_score", "category"])
    y = df["exam_score"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    numeric = X.select_dtypes(include="number").columns
    categorical = X.columns.difference(numeric)

    preprocessing = ColumnTransformer([
        ("numbers", SimpleImputer(strategy="median"), numeric),
        ("categories", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(drop="first", handle_unknown="ignore")
        ), categorical),
    ])

    model = make_pipeline(preprocessing, LinearRegression())
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)

    baseline = DummyRegressor(strategy="mean")
    baseline.fit(X_train, y_train)

    mae = mean_absolute_error(y_test, predicted)
    baseline_mae = mean_absolute_error(y_test, baseline.predict(X_test))
    r2 = r2_score(y_test, predicted)

    report.extend([
        "<h2>3. Прогноз балла</h2>",
        "<p>Для линейной регрессии использованы 80% данных для обучения и 20% для проверки.</p>",
        f"<p>Средняя абсолютная ошибка (MAE) — {mae:.2f} балла. "
        f"При прогнозе средним баллом ошибка — {baseline_mae:.2f} балла. R² — {r2:.3f}.</p>",
    ])

    student = pd.DataFrame(
        [[17, "Female", 2.9, 1.0, 2.4, "Yes", 86.0, 6.8,
          "Poor", 1, "High School", "Average", 6, "Yes"]],
        columns=X.columns
    )

    assert list(score_category([65, 65.01, 80, 80.01])) == ["A", "B", "B", "C"]

    score = model.predict(student)[0]
    category = score_category([score])[0]
    report.append(f"<p><strong>Прогноз для студента из условия — {score:.2f} балла, категория {category}.</strong></p>")

    page_start = """<!doctype html>
    <html lang="ru">
    <head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Лабораторная работа №1</title>
    <style>
    body { font: 16px/1.5 system-ui, sans-serif; max-width: 1000px; margin: 2rem auto; padding: 0 1rem; }
    img { max-width: 100%; height: auto; }
    table { border-collapse: collapse; display: block; overflow-x: auto; }
    th, td { border: 1px solid #ccc; padding: .35rem .6rem; }
    </style>
    </head>
    <body>
    """
    RESULT_FILE.write_text(page_start + "\n".join(report) + "\n</body>\n</html>\n", encoding="utf-8")
    print(f"Отчёт сохранён в {RESULT_FILE}")


if __name__ == "__main__":
    main()
