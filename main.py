"""Student performance prediction: small, reproducible data-mining coursework.
Run: python main.py
Uses the 2016 cohort for training and the 2015 cohort for independent testing.
"""
from pathlib import Path
import sqlite3

import matplotlib
matplotlib.use('Agg')  # allows saving plots without a graphical desktop
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
RESULTS = ROOT / 'results'
WAREHOUSE = ROOT / 'warehouse'
FEATURES = [f'ST.{n}' for n in range(1, 8)]
LABELS = ['A', 'B', 'C', 'D']


def load_and_clean(filename, cohort):
    """Validate values, remove complete duplicate rows, and create an analysis-ready table."""
    df = pd.read_csv(DATA / filename)
    expected = ['ID', *FEATURES, 'GGPA']
    if list(df.columns) != expected:
        raise ValueError(f'{filename}: expected columns {expected}, found {list(df.columns)}')
    if df.isna().any().any():
        raise ValueError(f'{filename}: missing values detected; inspect raw file before continuing')
    before = len(df)
    df = df.drop_duplicates().copy()
    if df['ID'].duplicated().any():
        raise ValueError(f'{filename}: duplicated student IDs inside the same cohort')
    for feature in FEATURES:
        if not df[feature].isin([-1, 0, 1]).all():
            raise ValueError(f'{filename}: invalid values in {feature}')
    if not df['GGPA'].isin(LABELS).all():
        raise ValueError(f'{filename}: unexpected graduation category')
    df.insert(0, 'cohort', cohort)
    print(f'{cohort}: {len(df)} rows loaded; {before-len(df)} exact duplicates removed')
    return df


def build_warehouse(train, test):
    """A tiny analytical warehouse: cohort dimension + student-performance fact table."""
    WAREHOUSE.mkdir(exist_ok=True)
    db_path = WAREHOUSE / 'students.db'
    with sqlite3.connect(db_path) as conn:
        conn.executescript('''
            DROP VIEW IF EXISTS vw_student_model_data;
            DROP TABLE IF EXISTS fact_student_performance;
            DROP TABLE IF EXISTS dim_cohort;
            CREATE TABLE dim_cohort (
                cohort_year INTEGER PRIMARY KEY,
                purpose TEXT NOT NULL
            );
            CREATE TABLE fact_student_performance (
                cohort_year INTEGER NOT NULL,
                student_id INTEGER NOT NULL,
                st1 INTEGER NOT NULL, st2 INTEGER NOT NULL,
                st3 INTEGER NOT NULL, st4 INTEGER NOT NULL,
                st5 INTEGER NOT NULL, st6 INTEGER NOT NULL,
                st7 INTEGER NOT NULL,
                graduation_category TEXT NOT NULL,
                PRIMARY KEY (cohort_year, student_id),
                FOREIGN KEY (cohort_year) REFERENCES dim_cohort(cohort_year)
            );
            CREATE VIEW vw_student_model_data AS
            SELECT cohort_year, student_id, st1, st2, st3, st4,
                   st5, st6, st7, graduation_category
            FROM fact_student_performance;
        ''')
        conn.executemany('INSERT INTO dim_cohort VALUES (?, ?)',
                         [(2016, 'training'), (2015, 'testing')])
        all_data = pd.concat([train, test], ignore_index=True)
        for row in all_data.itertuples(index=False, name=None):
            conn.execute('INSERT INTO fact_student_performance VALUES (?,?,?,?,?,?,?,?,?,?)', row)
        conn.commit()
    return db_path


def main():
    RESULTS.mkdir(exist_ok=True)
    DATA.mkdir(exist_ok=True)
    print('STEP 1: Load and preprocess data')
    train = load_and_clean('students_train_2016.csv', 2016)
    test = load_and_clean('students_test_2015.csv', 2015)
    train.to_csv(DATA / 'processed_train.csv', index=False)
    test.to_csv(DATA / 'processed_test.csv', index=False)

    print('\nSTEP 2: Build an analytical data warehouse (SQLite)')
    db_path = build_warehouse(train, test)
    with sqlite3.connect(db_path) as conn:
        prepared = pd.read_sql_query('SELECT * FROM vw_student_model_data', conn)
    train_ready = prepared[prepared['cohort_year'] == 2016]
    test_ready = prepared[prepared['cohort_year'] == 2015]
    warehouse_features = [f'st{i}' for i in range(1, 8)]
    X_train = train_ready[warehouse_features]
    y_train = train_ready['graduation_category']
    X_test = test_ready[warehouse_features]
    y_test = test_ready['graduation_category']

    print('\nSTEP 3: Train a Decision Tree')
    model = DecisionTreeClassifier(criterion='gini', random_state=42)
    model.fit(X_train, y_train)

    print('\nSTEP 4: Predict and evaluate on the separate 2015 cohort')
    predicted = model.predict(X_test)
    accuracy = accuracy_score(y_test, predicted)
    majority = y_train.mode().iloc[0]
    baseline_accuracy = accuracy_score(y_test, [majority] * len(y_test))
    print(f'Decision Tree accuracy: {accuracy:.2%} ({sum(y_test == predicted)}/{len(y_test)})')
    print(f'Majority-class baseline ({majority}) accuracy: {baseline_accuracy:.2%}')
    report = classification_report(y_test, predicted, labels=LABELS,
                                   zero_division=0, digits=3)
    print('\nClassification report:\n', report)
    (RESULTS / 'metrics.txt').write_text(
        f'Training: 2016 cohort, n={len(train)}\nTesting: 2015 cohort, n={len(test)}\n'
        f'Decision Tree accuracy: {accuracy:.2%}\n'
        f'Majority baseline ({majority}): {baseline_accuracy:.2%}\n\n'
        f'Classification report:\n{report}', encoding='utf-8')
    pd.DataFrame({'cohort': 2015, 'student_id': test_ready['student_id'].values,
                  'actual': y_test.values, 'predicted': predicted,
                  'correct': y_test.values == predicted}).to_csv(
                      RESULTS / 'predictions.csv', index=False)

    print('\nSTEP 5: Save the two diagrams')
    fig, ax = plt.subplots(figsize=(18, 9))
    plot_tree(model, feature_names=warehouse_features, class_names=model.classes_,
              filled=True, rounded=True, fontsize=8, ax=ax)
    ax.set_title('Decision Tree: 2016 training cohort')
    fig.savefig(RESULTS / 'decision_tree.png', dpi=160, bbox_inches='tight')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y_test, predicted, labels=LABELS,
                                           cmap='Blues', ax=ax, colorbar=False)
    ax.set_title('Test Confusion Matrix: 2015 cohort')
    fig.savefig(RESULTS / 'confusion_matrix.png', dpi=160, bbox_inches='tight')
    plt.close(fig)
    print(f'Finished. Check {RESULTS} for results and {db_path} for the warehouse.')


if __name__ == '__main__':
    main()
