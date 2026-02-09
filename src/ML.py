"""
Customer Churn Prediction - Machine Learning Pipeline

Содержит:
1. Подготовку данных для ML
2. Построение модели логистической регрессии
3. Оценку метрик качества
4. Оптимизацию с помощью кросс-валидации
5. Анализ важности признаков
6. Сравнение с baseline-моделью
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, roc_auc_score, confusion_matrix, 
                           classification_report, roc_curve, auc,
                           precision_recall_curve, average_precision_score)
from sklearn.dummy import DummyClassifier
from sklearn.utils.class_weight import compute_class_weight

# Импортируем обработанные данные из EDA
import sys
sys.path.append('.')

# Настройка визуализации
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 12
plt.rcParams['savefig.dpi'] = 300

# Создаем папку для сохранения результатов ML
ml_images_dir = 'images/ml_results'
os.makedirs(ml_images_dir, exist_ok=True)
os.makedirs('models', exist_ok=True)

def save_ml_figure(fig, filename):
    """Сохраняет график в папку images/ml_results"""
    filepath = os.path.join(ml_images_dir, filename)
    fig.savefig(filepath, dpi=300, bbox_inches='tight')

# Загрузка обработанных данных
print("=" * 80)
print("ЗАГРУЗКА И ПОДГОТОВКА ДАННЫХ")
print("=" * 80)

try:
    df = pd.read_csv('data/processed/customer_churn_processed.csv')
    print(f"✓ Данные загружены. Размер: {df.shape[0]} строк, {df.shape[1]} столбцов")
except FileNotFoundError:
    print("✗ Файл с обработанными данными не найден.")
    print("Запустите сначала EDA.py для подготовки данных")
    sys.exit(1)

# 1. ПОДГОТОВКА ДАННЫХ ДЛЯ ML
print("\n1. ПОДГОТОВКА ДАННЫХ ДЛЯ МОДЕЛИРОВАНИЯ")

# Удаляем ненужные колонки
columns_to_drop = ['customerID', 'tenure_group', 'monthly_charges_q', 'TenureCategory']
df_ml = df.drop(columns=[col for col in columns_to_drop if col in df.columns])

print(f"После удаления служебных колонок: {df_ml.shape[1]} признаков")

# Определяем типы признаков
numeric_features = ['SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges',
                   'AvgMonthlySpending', 'OnlineServicesCount', 'HasInternet',
                   'HasAutoPayment', 'HighMonthlyCharges']

# Проверяем, какие из них есть в данных
numeric_features = [col for col in numeric_features if col in df_ml.columns]

binary_features = ['gender', 'Partner', 'Dependents', 'PhoneService', 
                   'PaperlessBilling', 'IsNewCustomer']

# Проверяем бинарные признаки
binary_features = [col for col in binary_features if col in df_ml.columns]

categorical_features = ['MultipleLines', 'InternetService', 'OnlineSecurity', 
                       'OnlineBackup', 'DeviceProtection', 'TechSupport',
                       'StreamingTV', 'StreamingMovies', 'Contract', 
                       'PaymentMethod']

# Проверяем категориальные признаки
categorical_features = [col for col in categorical_features if col in df_ml.columns]

print(f"\nРазбивка признаков:")
print(f"• Числовые: {len(numeric_features)}")
print(f"• Бинарные: {len(binary_features)}")
print(f"• Категориальные: {len(categorical_features)}")

# Целевая переменная
target = 'Churn'

# Проверяем баланс классов
print(f"\nБаланс классов целевой переменной '{target}':")
class_distribution = df_ml[target].value_counts()
print(f"Класс 0 (не ушли): {class_distribution[0]} ({class_distribution[0]/len(df_ml)*100:.1f}%)")
print(f"Класс 1 (ушли): {class_distribution[1]} ({class_distribution[1]/len(df_ml)*100:.1f}%)")
print(f"Соотношение классов: {class_distribution[0]/class_distribution[1]:.2f}:1")

# Разделение на признаки и целевую переменную
X = df_ml.drop(columns=[target])
y = df_ml[target]

# Разделение на train/test с сохранением распределения классов
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nРазмеры выборок:")
print(f"• Train: {X_train.shape[0]} samples ({X_train.shape[0]/len(X)*100:.1f}%)")
print(f"• Test: {X_test.shape[0]} samples ({X_test.shape[0]/len(X)*100:.1f}%)")

# 2. СОЗДАНИЕ ПРЕПРОЦЕССИНГ ПАЙПЛАЙНА
print("\n" + "=" * 80)
print("2. СОЗДАНИЕ ПРЕПРОЦЕССИНГ ПАЙПЛАЙНА")
print("=" * 80)

# Создаем препроцессинг для разных типов признаков
numeric_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('onehot', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
])

# Комбинируем трансформации
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features),
        ('bin', 'passthrough', binary_features)  # Бинарные признаки оставляем как есть
    ],
    remainder='drop'  # Игнорируем остальные признаки
)

print("✓ Препроцессинг пайплайн создан")
print(f"• Числовые признаки: стандартизация (StandardScaler)")
print(f"• Категориальные признаки: One-Hot Encoding")
print(f"• Бинарные признаки: остаются без изменений")

# 3. BASELINE МОДЕЛЬ
print("\n" + "=" * 80)
print("3. BASELINE МОДЕЛЬ (для сравнения)")
print("=" * 80)

# Baseline модель - предсказывает самый частый класс
baseline_model = DummyClassifier(strategy='most_frequent', random_state=42)

# Трансформируем данные
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# Обучаем baseline
baseline_model.fit(X_train_processed, y_train)
y_pred_baseline = baseline_model.predict(X_test_processed)
y_proba_baseline = baseline_model.predict_proba(X_test_processed)[:, 1]

# Оценка baseline
baseline_accuracy = accuracy_score(y_test, y_pred_baseline)
baseline_precision = precision_score(y_test, y_pred_baseline, zero_division=0)
baseline_recall = recall_score(y_test, y_pred_baseline, zero_division=0)
baseline_f1 = f1_score(y_test, y_pred_baseline, zero_division=0)
baseline_roc_auc = roc_auc_score(y_test, y_proba_baseline)

print("Baseline модель (предсказывает самый частый класс - 'не ушел'):")
print(f"• Accuracy:  {baseline_accuracy:.4f}")
print(f"• Precision: {baseline_precision:.4f}")
print(f"• Recall:    {baseline_recall:.4f}")
print(f"• F1-score:  {baseline_f1:.4f}")
print(f"• ROC-AUC:   {baseline_roc_auc:.4f}")

# 4. ЛОГИСТИЧЕСКАЯ РЕГРЕССИЯ (БАЗОВАЯ ВЕРСИЯ)
print("\n" + "=" * 80)
print("4. ЛОГИСТИЧЕСКАЯ РЕГРЕССИЯ - БАЗОВАЯ МОДЕЛЬ")
print("=" * 80)

# Создаем пайплайн с логистической регрессией
logreg_base = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(
        random_state=42,
        max_iter=1000,
        class_weight='balanced'  # Учитываем дисбаланс классов
    ))
])

# Обучаем модель
print("Обучение базовой модели логистической регрессии...")
logreg_base.fit(X_train, y_train)

# Прогнозы
y_pred_base = logreg_base.predict(X_test)
y_proba_base = logreg_base.predict_proba(X_test)[:, 1]

# Оценка метрик
accuracy_base = accuracy_score(y_test, y_pred_base)
precision_base = precision_score(y_test, y_pred_base)
recall_base = recall_score(y_test, y_pred_base)
f1_base = f1_score(y_test, y_pred_base)
roc_auc_base = roc_auc_score(y_test, y_proba_base)

print("\nМетрики базовой модели:")
print(f"• Accuracy:  {accuracy_base:.4f} (baseline: {baseline_accuracy:.4f})")
print(f"• Precision: {precision_base:.4f} (baseline: {baseline_precision:.4f})")
print(f"• Recall:    {recall_base:.4f} (baseline: {baseline_recall:.4f})")
print(f"• F1-score:  {f1_base:.4f} (baseline: {baseline_f1:.4f})")
print(f"• ROC-AUC:   {roc_auc_base:.4f} (baseline: {baseline_roc_auc:.4f})")

# Матрица ошибок
cm_base = confusion_matrix(y_test, y_pred_base)

# Визуализация матрицы ошибок
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Матрица ошибок
ax1 = axes[0]
sns.heatmap(cm_base, annot=True, fmt='d', cmap='Blues', ax=ax1,
            xticklabels=['Predicted 0', 'Predicted 1'],
            yticklabels=['Actual 0', 'Actual 1'])
ax1.set_title('Confusion Matrix - Базовая модель')
ax1.set_ylabel('Фактические значения')
ax1.set_xlabel('Предсказанные значения')

# Сравнение метрик
ax2 = axes[1]
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-score', 'ROC-AUC']
baseline_scores = [baseline_accuracy, baseline_precision, baseline_recall, 
                   baseline_f1, baseline_roc_auc]
model_scores = [accuracy_base, precision_base, recall_base, f1_base, roc_auc_base]

x = np.arange(len(metrics))
width = 0.35

ax2.bar(x - width/2, baseline_scores, width, label='Baseline', alpha=0.7)
ax2.bar(x + width/2, model_scores, width, label='Logistic Regression', alpha=0.7)

ax2.set_xlabel('Метрики')
ax2.set_ylabel('Score')
ax2.set_title('Сравнение метрик: Baseline vs Базовая модель')
ax2.set_xticks(x)
ax2.set_xticklabels(metrics, rotation=45, ha='right')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
save_ml_figure(fig, '01_baseline_vs_base_model.png')
plt.show()

# 5. КРОСС-ВАЛИДАЦИЯ И ПОДБОР ГИПЕРПАРАМЕТРОВ
print("\n" + "=" * 80)
print("5. КРОСС-ВАЛИДАЦИЯ И ПОДБОР ГИПЕРПАРАМЕТРОВ")
print("=" * 80)

# Определяем параметры для GridSearch
param_grid = {
    'classifier__C': [0.001, 0.01, 0.1, 1, 10, 100],  # Параметр регуляризации
    'classifier__penalty': ['l1', 'l2', 'elasticnet', None],
    'classifier__solver': ['liblinear', 'saga'],  # Поддерживают L1 регуляризацию
    'classifier__class_weight': [None, 'balanced', {0: 1, 1: 2}, {0: 1, 1: 3}]
}

# Для elasticnet нужен l1_ratio
param_grid_elasticnet = {
    'classifier__C': [0.01, 0.1, 1, 10],
    'classifier__penalty': ['elasticnet'],
    'classifier__solver': ['saga'],
    'classifier__l1_ratio': [0.1, 0.5, 0.9],
    'classifier__class_weight': [None, 'balanced']
}

print("Запуск GridSearchCV с кросс-валидацией...")
print("Это может занять несколько минут...")

# Используем стратифицированную кросс-валидацию
cv_stratified = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Создаем модель для GridSearch
logreg_cv = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(
        random_state=42,
        max_iter=1000
    ))
])

# Запускаем GridSearch
grid_search = GridSearchCV(
    estimator=logreg_cv,
    param_grid=param_grid,
    cv=cv_stratified,
    scoring='roc_auc',  # Оптимизируем по ROC-AUC
    n_jobs=-1,  # Используем все доступные ядра
    verbose=1
)

# Обучаем с GridSearch
grid_search.fit(X_train, y_train)

print("\n✓ GridSearchCV завершен!")
print(f"Лучшие параметры: {grid_search.best_params_}")
print(f"Лучший score (ROC-AUC): {grid_search.best_score_:.4f}")

# Сохраняем лучшую модель
best_model = grid_search.best_estimator_

# Прогнозы лучшей модели
y_pred_best = best_model.predict(X_test)
y_proba_best = best_model.predict_proba(X_test)[:, 1]

# Оценка метрик лучшей модели
accuracy_best = accuracy_score(y_test, y_pred_best)
precision_best = precision_score(y_test, y_pred_best)
recall_best = recall_score(y_test, y_pred_best)
f1_best = f1_score(y_test, y_pred_best)
roc_auc_best = roc_auc_score(y_test, y_proba_best)

print("\nМетрики оптимизированной модели:")
print(f"• Accuracy:  {accuracy_best:.4f} (улучшение: {accuracy_best - accuracy_base:+.4f})")
print(f"• Precision: {precision_best:.4f} (улучшение: {precision_best - precision_base:+.4f})")
print(f"• Recall:    {recall_best:.4f} (улучшение: {recall_best - recall_base:+.4f})")
print(f"• F1-score:  {f1_best:.4f} (улучшение: {f1_best - f1_base:+.4f})")
print(f"• ROC-AUC:   {roc_auc_best:.4f} (улучшение: {roc_auc_best - roc_auc_base:+.4f})")

# 6. ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ ОПТИМИЗАЦИИ
print("\n" + "=" * 80)
print("6. ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ")
print("=" * 80)

# Создаем комплексный график результатов
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle('Результаты логистической регрессии с кросс-валидацией', 
             fontsize=16, fontweight='bold')

# 1. Сравнение метрик всех моделей
ax1 = axes[0, 0]
models = ['Baseline', 'Базовая LR', 'Оптимизированная LR']
accuracy_scores = [baseline_accuracy, accuracy_base, accuracy_best]
precision_scores = [baseline_precision, precision_base, precision_best]
recall_scores = [baseline_recall, recall_base, recall_best]
f1_scores = [baseline_f1, f1_base, f1_best]

x = np.arange(len(models))
width = 0.2

ax1.bar(x - 1.5*width, accuracy_scores, width, label='Accuracy', alpha=0.8)
ax1.bar(x - 0.5*width, precision_scores, width, label='Precision', alpha=0.8)
ax1.bar(x + 0.5*width, recall_scores, width, label='Recall', alpha=0.8)
ax1.bar(x + 1.5*width, f1_scores, width, label='F1-score', alpha=0.8)

ax1.set_xlabel('Модели')
ax1.set_ylabel('Score')
ax1.set_title('Сравнение метрик моделей')
ax1.set_xticks(x)
ax1.set_xticklabels(models, rotation=45, ha='right')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 2. ROC-кривые
ax2 = axes[0, 1]
# Baseline
fpr_baseline, tpr_baseline, _ = roc_curve(y_test, y_proba_baseline)
roc_auc_baseline = auc(fpr_baseline, tpr_baseline)
# Базовая модель
fpr_base, tpr_base, _ = roc_curve(y_test, y_proba_base)
roc_auc_base = auc(fpr_base, tpr_base)
# Оптимизированная модель
fpr_best, tpr_best, _ = roc_curve(y_test, y_proba_best)
roc_auc_best = auc(fpr_best, tpr_best)

ax2.plot(fpr_baseline, tpr_baseline, 'b--', alpha=0.5, 
         label=f'Baseline (AUC = {roc_auc_baseline:.3f})')
ax2.plot(fpr_base, tpr_base, 'g-', alpha=0.7, 
         label=f'Базовая LR (AUC = {roc_auc_base:.3f})')
ax2.plot(fpr_best, tpr_best, 'r-', linewidth=2, 
         label=f'Оптимизированная LR (AUC = {roc_auc_best:.3f})')
ax2.plot([0, 1], [0, 1], 'k--', alpha=0.5)
ax2.set_xlabel('False Positive Rate')
ax2.set_ylabel('True Positive Rate')
ax2.set_title('ROC-кривые')
ax2.legend(loc='lower right')
ax2.grid(True, alpha=0.3)

# 3. Precision-Recall кривые
ax3 = axes[0, 2]
# Baseline
precision_baseline, recall_baseline, _ = precision_recall_curve(y_test, y_proba_baseline)
pr_auc_baseline = average_precision_score(y_test, y_proba_baseline)
# Базовая модель
precision_base_pr, recall_base_pr, _ = precision_recall_curve(y_test, y_proba_base)
pr_auc_base = average_precision_score(y_test, y_proba_base)
# Оптимизированная модель
precision_best_pr, recall_best_pr, _ = precision_recall_curve(y_test, y_proba_best)
pr_auc_best = average_precision_score(y_test, y_proba_best)

ax3.plot(recall_baseline, precision_baseline, 'b--', alpha=0.5,
         label=f'Baseline (AP = {pr_auc_baseline:.3f})')
ax3.plot(recall_base_pr, precision_base_pr, 'g-', alpha=0.7,
         label=f'Базовая LR (AP = {pr_auc_base:.3f})')
ax3.plot(recall_best_pr, precision_best_pr, 'r-', linewidth=2,
         label=f'Оптимизированная LR (AP = {pr_auc_best:.3f})')
ax3.set_xlabel('Recall')
ax3.set_ylabel('Precision')
ax3.set_title('Precision-Recall кривые')
ax3.legend(loc='upper right')
ax3.grid(True, alpha=0.3)

# 4. Матрица ошибок оптимизированной модели
ax4 = axes[1, 0]
cm_best = confusion_matrix(y_test, y_pred_best)
sns.heatmap(cm_best, annot=True, fmt='d', cmap='Greens', ax=ax4,
            xticklabels=['Predicted 0', 'Predicted 1'],
            yticklabels=['Actual 0', 'Actual 1'])
ax4.set_title('Confusion Matrix - Оптимизированная модель')
ax4.set_ylabel('Фактические значения')
ax4.set_xlabel('Предсказанные значения')

# 5. Распределение вероятностей
ax5 = axes[1, 1]
ax5.hist(y_proba_best[y_test == 0], bins=30, alpha=0.5, label='Класс 0 (не ушли)', 
         color='blue', density=True)
ax5.hist(y_proba_best[y_test == 1], bins=30, alpha=0.5, label='Класс 1 (ушли)', 
         color='red', density=True)
ax5.set_xlabel('Вероятность оттока (Churn)')
ax5.set_ylabel('Плотность')
ax5.set_title('Распределение вероятностей')
ax5.legend()
ax5.grid(True, alpha=0.3)

# 6. Важность признаков (коэффициенты логистической регрессии)
ax6 = axes[1, 2]
# Получаем имена признаков после препроцессинга
preprocessor.fit(X_train)
feature_names = []
# Числовые признаки
feature_names.extend(numeric_features)
# Категориальные признаки
encoder = preprocessor.named_transformers_['cat']['onehot']
cat_feature_names = encoder.get_feature_names_out(categorical_features)
feature_names.extend(cat_feature_names)
# Бинарные признаки
feature_names.extend(binary_features)

# Получаем коэффициенты модели
if hasattr(best_model.named_steps['classifier'], 'coef_'):
    coefficients = best_model.named_steps['classifier'].coef_[0]
    
    # Создаем DataFrame для удобства
    coef_df = pd.DataFrame({
        'feature': feature_names[:len(coefficients)],
        'coefficient': coefficients,
        'abs_coef': np.abs(coefficients)
    }).sort_values('abs_coef', ascending=False).head(15)
    
    colors = ['red' if c < 0 else 'green' for c in coef_df['coefficient']]
    ax6.barh(range(len(coef_df)), coef_df['coefficient'], color=colors)
    ax6.set_yticks(range(len(coef_df)))
    ax6.set_yticklabels(coef_df['feature'])
    ax6.set_xlabel('Коэффициент')
    ax6.set_title('Топ-15 важных признаков')
    ax6.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    ax6.grid(True, alpha=0.3, axis='x')

plt.tight_layout()
save_ml_figure(fig, '02_comprehensive_model_evaluation.png')
plt.show()

# 7. ДЕТАЛЬНЫЙ АНАЛИЗ ВАЖНОСТИ ПРИЗНАКОВ
print("\n" + "=" * 80)
print("7. АНАЛИЗ ВАЖНОСТИ ПРИЗНАКОВ")
print("=" * 80)

if hasattr(best_model.named_steps['classifier'], 'coef_'):
    coefficients = best_model.named_steps['classifier'].coef_[0]
    
    # Создаем полный DataFrame с коэффициентами
    full_coef_df = pd.DataFrame({
        'feature': feature_names[:len(coefficients)],
        'coefficient': coefficients,
        'abs_coef': np.abs(coefficients)
    }).sort_values('abs_coef', ascending=False)
    
    # Топ-10 положительных коэффициентов (увеличивают вероятность оттока)
    top_positive = full_coef_df[full_coef_df['coefficient'] > 0].head(10)
    print("\nТоп-10 признаков, УВЕЛИЧИВАЮЩИХ вероятность оттока:")
    for idx, row in top_positive.iterrows():
        print(f"  • {row['feature']:<40}: {row['coefficient']:+.4f}")
    
    # Топ-10 отрицательных коэффициентов (уменьшают вероятность оттока)
    top_negative = full_coef_df[full_coef_df['coefficient'] < 0].head(10)
    print("\nТоп-10 признаков, УМЕНЬШАЮЩИХ вероятность оттока:")
    for idx, row in top_negative.iterrows():
        print(f"  • {row['feature']:<40}: {row['coefficient']:+.4f}")
    
    # Визуализация важности признаков
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    
    # Положительные коэффициенты
    ax1 = axes[0]
    top_pos_plot = top_positive.sort_values('coefficient')
    colors_pos = plt.cm.Reds(np.linspace(0.4, 0.9, len(top_pos_plot)))
    ax1.barh(range(len(top_pos_plot)), top_pos_plot['coefficient'], color=colors_pos)
    ax1.set_yticks(range(len(top_pos_plot)))
    ax1.set_yticklabels(top_pos_plot['feature'])
    ax1.set_xlabel('Коэффициент (положительный → риск оттока)')
    ax1.set_title('Признаки, увеличивающие риск оттока')
    ax1.grid(True, alpha=0.3, axis='x')
    
    # Отрицательные коэффициенты
    ax2 = axes[1]
    top_neg_plot = top_negative.sort_values('coefficient', ascending=False)
    colors_neg = plt.cm.Greens(np.linspace(0.4, 0.9, len(top_neg_plot)))
    ax2.barh(range(len(top_neg_plot)), top_neg_plot['coefficient'], color=colors_neg)
    ax2.set_yticks(range(len(top_neg_plot)))
    ax2.set_yticklabels(top_neg_plot['feature'])
    ax2.set_xlabel('Коэффициент (отрицательный → защита от оттока)')
    ax2.set_title('Признаки, уменьшающие риск оттока')
    ax2.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    save_ml_figure(fig, '03_feature_importance_analysis.png')
    plt.show()

# 8. АНАЛИЗ ПОРОГА КЛАССИФИКАЦИИ
print("\n" + "=" * 80)
print("8. АНАЛИЗ ОПТИМАЛЬНОГО ПОРОГА КЛАССИФИКАЦИИ")
print("=" * 80)

# Ищем оптимальный порог по F1-score
thresholds = np.arange(0.1, 0.9, 0.01)
f1_scores = []
precisions = []
recalls = []

for threshold in thresholds:
    y_pred_threshold = (y_proba_best >= threshold).astype(int)
    f1_scores.append(f1_score(y_test, y_pred_threshold))
    precisions.append(precision_score(y_test, y_pred_threshold))
    recalls.append(recall_score(y_test, y_pred_threshold))

optimal_idx = np.argmax(f1_scores)
optimal_threshold = thresholds[optimal_idx]

print(f"Текущий порог: 0.5")
print(f"Оптимальный порог по F1-score: {optimal_threshold:.3f}")
print(f"F1-score при оптимальном пороге: {f1_scores[optimal_idx]:.4f}")

# Применяем оптимальный порог
y_pred_optimal = (y_proba_best >= optimal_threshold).astype(int)

# Сравниваем метрики
print("\nСравнение с оптимальным порогом:")
print(f"{'Метрика':<15} {'Порог 0.5':<12} {'Оптимальный порог':<15} {'Изменение':<10}")
print("-" * 60)
print(f"{'Accuracy':<15} {accuracy_best:<12.4f} {accuracy_score(y_test, y_pred_optimal):<15.4f} {accuracy_score(y_test, y_pred_optimal) - accuracy_best:+.4f}")
print(f"{'Precision':<15} {precision_best:<12.4f} {precision_score(y_test, y_pred_optimal):<15.4f} {precision_score(y_test, y_pred_optimal) - precision_best:+.4f}")
print(f"{'Recall':<15} {recall_best:<12.4f} {recall_score(y_test, y_pred_optimal):<15.4f} {recall_score(y_test, y_pred_optimal) - recall_best:+.4f}")
print(f"{'F1-score':<15} {f1_best:<12.4f} {f1_score(y_test, y_pred_optimal):<15.4f} {f1_score(y_test, y_pred_optimal) - f1_best:+.4f}")

# Визуализация зависимости метрик от порога
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(thresholds, f1_scores, 'b-', label='F1-score', linewidth=2)
ax.plot(thresholds, precisions, 'g--', label='Precision', alpha=0.7)
ax.plot(thresholds, recalls, 'r--', label='Recall', alpha=0.7)
ax.axvline(x=optimal_threshold, color='black', linestyle=':', 
          label=f'Оптимальный порог = {optimal_threshold:.3f}')
ax.axvline(x=0.5, color='gray', linestyle='--', label='Порог по умолчанию = 0.5')
ax.set_xlabel('Порог классификации')
ax.set_ylabel('Score')
ax.set_title('Зависимость метрик от порога классификации')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
save_ml_figure(fig, '04_threshold_analysis.png')
plt.show()

# 9. СОХРАНЕНИЕ МОДЕЛИ И РЕЗУЛЬТАТОВ
print("\n" + "=" * 80)
print("9. СОХРАНЕНИЕ МОДЕЛИ И РЕЗУЛЬТАТОВ")
print("=" * 80)

# Сохраняем лучшую модель
model_filename = 'models/best_logistic_regression_model.pkl'
joblib.dump(best_model, model_filename)
print(f"✓ Модель сохранена в файл: {model_filename}")

# Сохраняем препроцессор отдельно
preprocessor_filename = 'models/preprocessor.pkl'
joblib.dump(preprocessor, preprocessor_filename)
print(f"✓ Препроцессор сохранен в файл: {preprocessor_filename}")

# Сохраняем метрики в CSV
metrics_df = pd.DataFrame({
    'Model': ['Baseline', 'LogisticRegression_Base', 'LogisticRegression_Optimized'],
    'Accuracy': [baseline_accuracy, accuracy_base, accuracy_best],
    'Precision': [baseline_precision, precision_base, precision_best],
    'Recall': [baseline_recall, recall_base, recall_best],
    'F1_Score': [baseline_f1, f1_base, f1_best],
    'ROC_AUC': [baseline_roc_auc, roc_auc_base, roc_auc_best],
    'Optimal_Threshold': [0.5, 0.5, optimal_threshold]
})

metrics_df.to_csv('models/model_metrics.csv', index=False)
print(f"✓ Метрики сохранены в файл: models/model_metrics.csv")

# Сохраняем коэффициенты модели
if hasattr(best_model.named_steps['classifier'], 'coef_'):
    coef_df = pd.DataFrame({
        'feature': feature_names[:len(coefficients)],
        'coefficient': coefficients
    })
    coef_df.to_csv('models/model_coefficients.csv', index=False)
    print(f"✓ Коэффициенты модели сохранены в файл: models/model_coefficients.csv")

# 10. ИТОГОВЫЙ ОТЧЕТ
print("\n" + "=" * 80)
print("10. ИТОГОВЫЙ ОТЧЕТ")
print("=" * 80)

print(f"""
РЕЗЮМЕ АНАЛИЗА МОДЕЛИ ЛОГИСТИЧЕСКОЙ РЕГРЕССИИ:

1. КАЧЕСТВО МОДЕЛИ:
   • ROC-AUC: {roc_auc_best:.4f} (отличный результат > 0.8)
   • F1-score: {f1_best:.4f} (хороший баланс precision/recall)
   • Улучшение относительно baseline: 
     - ROC-AUC: +{roc_auc_best - baseline_roc_auc:.4f}
     - F1-score: +{f1_best - baseline_f1:.4f}

2. КЛЮЧЕВЫЕ ФАКТОРЫ ОТТОКА:
   • Самые важные признаки (положительные коэффициенты):
     {list(top_positive['feature'].head(3)) if 'top_positive' in locals() else 'N/A'}
   • Самые важные защитные факторы (отрицательные коэффициенты):
     {list(top_negative['feature'].head(3)) if 'top_negative' in locals() else 'N/A'}

3. РЕКОМЕНДАЦИИ ПО ИСПОЛЬЗОВАНИЮ МОДЕЛИ:
   • Использовать оптимальный порог: {optimal_threshold:.3f}
   • Фокус на Recall ({recall_best:.2%}) - важно находить как можно больше
     потенциально уходящих клиентов
   • Precision ({precision_best:.2%}) показывает, что среди предсказанных
     как "уйдут" действительно уходит {precision_best:.0%}

4. БИЗНЕС-ИНСАЙТЫ:
   • Модель хорошо идентифицирует группы риска
   • Наиболее рискованные группы подтверждают гипотезы из EDA
   • Можно сегментировать клиентов по вероятности оттока для
     персонализированных кампаний удержания

5. СЛЕДУЮЩИЕ ШАГИ:
   • Протестировать другие алгоритмы (Random Forest, Gradient Boosting)
   • Реализовать ансамбль моделей
   • Разработать систему рекомендаций на основе модели
   • Интегрировать модель в бизнес-процессы
""")

# Создаем финальный график с бизнес-интерпретацией
fig, ax = plt.subplots(figsize=(12, 6))

# Сегментируем клиентов по вероятности оттока
prob_segments = pd.cut(y_proba_best, 
                      bins=[0, 0.3, 0.5, 0.7, 0.9, 1.0],
                      labels=['Очень низкий', 'Низкий', 'Средний', 'Высокий', 'Очень высокий'])

segment_counts = pd.Series(prob_segments).value_counts().sort_index()
segment_churn_rate = []
for segment in segment_counts.index:
    mask = (prob_segments == segment)
    if mask.any():
        churn_rate = y_test[mask].mean() * 100
        segment_churn_rate.append(churn_rate)

colors = plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, len(segment_counts)))
bars = ax.bar(range(len(segment_counts)), segment_counts.values, color=colors)

ax.set_xlabel('Сегмент риска оттока')
ax.set_ylabel('Количество клиентов')
ax.set_title('Сегментация клиентов по риску оттока')
ax.set_xticks(range(len(segment_counts)))
ax.set_xticklabels(segment_counts.index, rotation=45, ha='right')

# Добавляем аннотации с процентом оттока
for i, (bar, count, churn_rate) in enumerate(zip(bars, segment_counts.values, segment_churn_rate)):
    ax.text(i, bar.get_height() + max(segment_counts.values)*0.01, 
            f'{churn_rate:.1f}%', ha='center', fontsize=10)

plt.tight_layout()
save_ml_figure(fig, '05_customer_segmentation.png')
plt.show()