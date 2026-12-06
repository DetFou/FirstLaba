from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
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
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(x_train, y_train)
    prediction = baseline.predict(x_test)

    counts = pd.DataFrame({
        "Обучение": y_train.value_counts().reindex(LABELS),
        "Тест": y_test.value_counts().reindex(LABELS),
    })
    accuracy = accuracy_score(y_test, prediction)
    f1 = f1_score(y_test, prediction, labels=LABELS, average="macro")

    print("Задание 3. Подготовка данных и базовый прогноз")
    print(f"Обучение: {len(x_train)} строк, тест: {len(x_test)} строк.")
    print(f"Признаков после предобработки: {x_train.shape[1]}.")
    print(counts.to_string())
    print(f"Базовый прогноз по самому частому классу: {prediction[0]}.")
    print(f"Accuracy: {accuracy:.3f}. F1 macro: {f1:.3f}.")


if __name__ == "__main__":
    main()
