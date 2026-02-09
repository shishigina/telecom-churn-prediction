"""
Customer Churn Analysis Project

Анализ оттока клиентов телеком-компании.
Датасет содержит информацию о клиентах, их услугах, контрактах и платежах.

ОПИСАНИЕ ПРИЗНАКОВ ДАТАСЕТА:
============================
ДЕМОГРАФИЧЕСКИЕ ПРИЗНАКИ:
------------------------
customerID      : Уникальный ID клиента
gender          : Пол клиента (Male/Female)
SeniorCitizen   : Пенсионер или нет (1/0)
Partner         : Наличие партнера/супруга (Yes/No)
Dependents      : Наличие иждивенцев (детей, родственников) (Yes/No)

ИНФОРМАЦИЯ ОБ УСЛУГАХ:
---------------------
tenure          : Количество месяцев пользования услугами компании (0-72)
PhoneService    : Наличие телефонной услуги (Yes/No)
MultipleLines   : Несколько телефонных линий (Yes/No/No phone service)
InternetService : Тип интернет-сервиса (DSL/Fiber optic/No)
OnlineSecurity  : Услуга онлайн-безопасности (Yes/No/No internet service)
OnlineBackup    : Услуга онлайн-резервного копирования (Yes/No/No internet service)
DeviceProtection: Услуга защиты устройств (Yes/No/No internet service)
TechSupport     : Услуга технической поддержки (Yes/No/No internet service)
StreamingTV     : Услуга потокового ТВ (Yes/No/No internet service)
StreamingMovies : Услуга потоковых фильмов (Yes/No/No internet service)

ИНФОРМАЦИЯ О КОНТРАКТЕ И ОПЛАТЕ:
-------------------------------
Contract        : Тип контракта (Month-to-month/One year/Two year)
PaperlessBilling: Использование безбумажного счета (Yes/No)
PaymentMethod   : Способ оплаты (Electronic check/Mailed check/
                 Bank transfer (automatic)/Credit card (automatic))

ФИНАНСОВАЯ ИНФОРМАЦИЯ:
---------------------
MonthlyCharges  : Ежемесячная сумма платежа ($)
TotalCharges    : Общая сумма платежей за все время ($)

ЦЕЛЕВАЯ ПЕРЕМЕННАЯ:
------------------
Churn           : Отток клиента - покинул ли компанию (Yes/No)

ВАЖНЫЕ ЗАВИСИМОСТИ МЕЖДУ ПРИЗНАКАМИ:
-----------------------------------
1. Если InternetService = "No", то все онлайн-услуги = "No internet service"
2. TotalCharges = tenure × MonthlyCharges (примерно)
3. Чем больше tenure, тем ниже вероятность оттока
4. Помесячные контракты имеют самый высокий риск оттока
5. Автоматические платежи снижают вероятность оттока
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from scipy import stats
from scipy.stats import chi2_contingency

# Создаем папку для сохранения графиков
images_dir = 'images'
os.makedirs(images_dir, exist_ok=True)

# Настройка визуализации
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 12
plt.rcParams['savefig.dpi'] = 300  
plt.rcParams['savefig.bbox'] = 'tight' 

# Функция для сохранения графиков
def save_figure(fig, filename, subfolder=''):
    """Сохраняет график в папку images"""
    if subfolder:
        folder_path = os.path.join(images_dir, subfolder)
        os.makedirs(folder_path, exist_ok=True)
        filepath = os.path.join(folder_path, filename)
    else:
        filepath = os.path.join(images_dir, filename)
    
    fig.savefig(filepath, dpi=300, bbox_inches='tight')

# Загрузка данных
df = pd.read_csv('data/raw/data.csv')

# 1. Обзор данных
print("=" * 80)
print("1. ОБЗОР ДАННЫХ")
print("=" * 80)
print(f"Размер датасета: {df.shape[0]} строк, {df.shape[1]} столбцов")
print("\nПервые 5 строк:")
print(df.head())
print("\nИнформация о столбцах:")
print(df.info())

# 2. Проверка пропущенных значений
print("\n" + "=" * 80)
print("2. ПРОВЕРКА ПРОПУЩЕННЫХ ЗНАЧЕНИЙ")
print("=" * 80)
missing_values = df.isnull().sum()
print(missing_values)

# 3. Преобразование типов данных
print("\n" + "=" * 80)
print("3. ПРЕОБРАЗОВАНИЕ ТИПОВ ДАННЫХ И КАТЕГОРИАЛЬНЫХ ПЕРЕМЕННЫХ")
print("=" * 80)

# Преобразуем TotalCharges в числовой тип (с обработкой ошибок)
print("Преобразование TotalCharges в числовой тип...")
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
missing_after_conversion = df['TotalCharges'].isnull().sum()
print(f"Пропусков в TotalCharges после преобразования: {missing_after_conversion}")

# Преобразуем бинарные категориальные переменные
binary_columns = ['gender', 'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling', 'Churn']
for col in binary_columns:
    if col in df.columns:
        print(f"\n{col}: {df[col].unique()}")
        if col == 'gender':
            # Для gender: Female=1, Male=0
            df[col] = df[col].map({'Female': 1, 'Male': 0})
        else:
            # Для остальных: Yes=1, No=0
            df[col] = df[col].map({'Yes': 1, 'No': 0})

# Проверим другие категориальные переменные
categorical_cols = ['MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
                   'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
                   'Contract', 'PaymentMethod']

print("\nУникальные значения в категориальных переменных:")
for col in categorical_cols:
    if col in df.columns:
        print(f"\n{col}:")
        print(df[col].value_counts().head())

# 4. Базовая статистика
print("\n" + "=" * 80)
print("4. БАЗОВАЯ СТАТИСТИКА")
print("=" * 80)

# Числовые переменные
numeric_cols = ['SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges']
print("Статистика числовых переменных:")
print(df[numeric_cols].describe())

print("\nСтатистика по целевой переменной (Churn):")
churn_counts = df['Churn'].value_counts()
print(churn_counts)
print(f"\nПроцент оттока: {df['Churn'].mean()*100:.2f}%")
print(f"Соотношение классов: {churn_counts[0]/churn_counts[1]:.2f}:1 (несбалансированные данные)")

# 5. Визуализация распределения целевой переменной
print("\n" + "=" * 80)
print("5. ВИЗУАЛИЗАЦИЯ РАСПРЕДЕЛЕНИЙ")
print("=" * 80)

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Распределение ключевых переменных', fontsize=16, fontweight='bold')

# Распределение оттока
ax1 = axes[0, 0]
churn_counts = df['Churn'].value_counts()
colors = ['lightgreen', 'lightcoral']
labels = ['Не ушли (0)', 'Ушли (1)']
ax1.pie(churn_counts.values, labels=labels, autopct='%1.1f%%', 
        colors=colors, startangle=90)
ax1.set_title('Распределение оттока клиентов')

# Распределение tenure
ax2 = axes[0, 1]
ax2.hist(df['tenure'], bins=30, edgecolor='black', alpha=0.7)
ax2.set_xlabel('Время пользования (месяцы)')
ax2.set_ylabel('Частота')
ax2.set_title('Распределение времени пользования услугами')
ax2.axvline(df['tenure'].mean(), color='red', linestyle='--', 
           label=f'Среднее: {df["tenure"].mean():.1f}')
ax2.legend()

# Распределение MonthlyCharges
ax3 = axes[0, 2]
ax3.hist(df['MonthlyCharges'], bins=30, edgecolor='black', alpha=0.7, color='skyblue')
ax3.set_xlabel('Ежемесячные платежи ($)')
ax3.set_ylabel('Частота')
ax3.set_title('Распределение ежемесячных платежей')
ax3.axvline(df['MonthlyCharges'].mean(), color='red', linestyle='--', 
           label=f'Среднее: {df["MonthlyCharges"].mean():.1f}')
ax3.legend()

# Распределение TotalCharges 
ax4 = axes[1, 0]
valid_charges = df['TotalCharges'].dropna()
ax4.hist(valid_charges, bins=30, edgecolor='black', alpha=0.7, color='orange')
ax4.set_xlabel('Общие платежи ($)')
ax4.set_ylabel('Частота')
ax4.set_title('Распределение общих платежей')
ax4.axvline(valid_charges.mean(), color='red', linestyle='--', 
           label=f'Среднее: {valid_charges.mean():.1f}')
ax4.legend()

# Распределение SeniorCitizen
ax5 = axes[1, 1]
senior_counts = df['SeniorCitizen'].value_counts()
ax5.bar(['Не пенсионер (0)', 'Пенсионер (1)'], senior_counts.values, 
        color=['lightblue', 'salmon'])
ax5.set_ylabel('Количество клиентов')
ax5.set_title('Распределение по возрасту')
for i, v in enumerate(senior_counts.values):
    ax5.text(i, v + 50, str(v), ha='center')

# Распределение Contract
ax6 = axes[1, 2]
if 'Contract' in df.columns:
    contract_counts = df['Contract'].value_counts()
    colors = ['lightcoral', 'lightgreen', 'lightblue']
    ax6.bar(contract_counts.index, contract_counts.values, color=colors)
    ax6.set_xlabel('Тип контракта')
    ax6.set_ylabel('Количество клиентов')
    ax6.set_title('Распределение по типу контракта')
    ax6.tick_params(axis='x', rotation=45)
    for i, v in enumerate(contract_counts.values):
        ax6.text(i, v + 50, str(v), ha='center')

plt.tight_layout()
save_figure(fig, '01_distribution_analysis.png', 'eda')
plt.show()

# 6. Анализ оттока по ключевым переменным
print("\n" + "=" * 80)
print("6. АНАЛИЗ ОТТОКА ПО КЛЮЧЕВЫМ ПЕРЕМЕННЫМ")
print("=" * 80)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Отток клиентов по ключевым переменным', fontsize=16, fontweight='bold')

# Отток по типу контракта
ax1 = axes[0, 0]
if 'Contract' in df.columns:
    contract_churn = df.groupby('Contract')['Churn'].mean().sort_values(ascending=False)
    colors = ['lightcoral', 'lightgreen', 'lightblue']
    ax1.bar(contract_churn.index, contract_churn.values * 100, color=colors)
    ax1.set_xlabel('Тип контракта')
    ax1.set_ylabel('Процент оттока (%)')
    ax1.set_title('Отток по типу контракта')
    ax1.tick_params(axis='x', rotation=45)
    for i, v in enumerate(contract_churn.values * 100):
        ax1.text(i, v + 1, f'{v:.1f}%', ha='center')
    # Добавляем аннотацию о максимальном оттоке
    max_churn = contract_churn.max() * 100
    ax1.annotate(f'Максимальный отток: {max_churn:.1f}%', 
                xy=(0, max_churn), xytext=(0.5, max_churn + 5),
                arrowprops=dict(arrowstyle='->', color='red'),
                fontsize=10, color='red')

# Отток по интернет-сервису
ax2 = axes[0, 1]
if 'InternetService' in df.columns:
    internet_churn = df.groupby('InternetService')['Churn'].mean().sort_values(ascending=False)
    colors = ['lightcoral', 'lightblue', 'lightgreen']
    ax2.bar(internet_churn.index, internet_churn.values * 100, color=colors)
    ax2.set_xlabel('Тип интернет-сервиса')
    ax2.set_ylabel('Процент оттока (%)')
    ax2.set_title('Отток по типу интернет-сервиса')
    ax2.tick_params(axis='x', rotation=45)
    for i, v in enumerate(internet_churn.values * 100):
        ax2.text(i, v + 1, f'{v:.1f}%', ha='center')

# Отток по времени пользования
ax3 = axes[1, 0]
# Группируем tenure на осмысленные группы
df['tenure_group'] = pd.cut(df['tenure'], bins=[0, 3, 6, 12, 24, 36, 48, 72], 
                           labels=['0-3 мес', '4-6 мес', '7-12 мес', '1-2 года', 
                                   '2-3 года', '3-4 года', '>4 лет'])
tenure_churn = df.groupby('tenure_group', observed=True)['Churn'].mean()
colors = plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, len(tenure_churn)))
ax3.bar(tenure_churn.index, tenure_churn.values * 100, color=colors)
ax3.set_xlabel('Время пользования')
ax3.set_ylabel('Процент оттока (%)')
ax3.set_title('Отток по времени пользования услугами')
ax3.tick_params(axis='x', rotation=45)
for i, v in enumerate(tenure_churn.values * 100):
    ax3.text(i, v + 0.5, f'{v:.1f}%', ha='center', fontsize=9)

# Отток по ежемесячным платежам
ax4 = axes[1, 1]
# Группируем MonthlyCharges на квартили
df['monthly_charges_q'] = pd.qcut(df['MonthlyCharges'], q=5, 
                                 labels=['0-20%', '20-40%', '40-60%', '60-80%', '80-100%'])
charges_churn = df.groupby('monthly_charges_q', observed=True)['Churn'].mean()
colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(charges_churn)))
ax4.bar(range(len(charges_churn)), charges_churn.values * 100, color=colors)
ax4.set_xlabel('Квинтили ежемесячных платежей')
ax4.set_ylabel('Процент оттока (%)')
ax4.set_title('Отток по ежемесячным платежам (по квинтилям)')
ax4.set_xticks(range(len(charges_churn)))
ax4.set_xticklabels(charges_churn.index, rotation=45, ha='right')
for i, v in enumerate(charges_churn.values * 100):
    ax4.text(i, v + 0.5, f'{v:.1f}%', ha='center')

plt.tight_layout()
save_figure(fig, '02_churn_by_key_factors.png', 'eda')
plt.show()

# 7. Корреляционный анализ
print("\n" + "=" * 80)
print("7. КОРРЕЛЯЦИОННЫЙ АНАЛИЗ")
print("=" * 80)

corr_df = df.copy()

# Для корреляции Пирсона используем только числовые переменные
numeric_vars = ['SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges', 
                'gender', 'Partner', 'Dependents', 'PhoneService', 
                'PaperlessBilling', 'Churn']

# Удаляем пропуски в TotalCharges для корреляции
corr_numeric = corr_df[numeric_vars].dropna()

# Рассчитываем корреляционную матрицу
correlation_matrix = corr_numeric.corr(method='pearson')

# Визуализируем корреляционную матрицу
fig = plt.figure(figsize=(12, 10))
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
            center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Корреляционная матрица (метод Пирсона)', fontsize=16, fontweight='bold')
plt.tight_layout()
save_figure(fig, '03_correlation_matrix.png', 'eda')
plt.show()

# Корреляция с целевой переменной Churn
print("\nКорреляция с целевой переменной Churn (метод Пирсона):")
churn_corr = correlation_matrix['Churn'].sort_values(ascending=False)
for var, corr in churn_corr.items():
    if var != 'Churn':
        direction = "положительная" if corr > 0 else "отрицательная"
        print(f"{var:<20}: {corr:7.4f} ({direction})")

print("\nВажное замечание: Корреляция Пирсона показывает линейную связь между числовыми переменными.")
print("Для категориальных переменных используем тест хи-квадрат в разделе статистических тестов.")

# 8. Обработка зависимостей между признаками
print("\n" + "=" * 80)
print("8. ОБРАБОТКА ЗАВИСИМОСТЕЙ МЕЖДУ ПРИЗНАКАМИ")
print("=" * 80)

# 8.1. Обработка пропусков в TotalCharges
print("8.1. Обработка пропусков в TotalCharges:")

# Анализируем пропуски
missing_totalcharges = df['TotalCharges'].isnull().sum()
print(f"Количество пропусков: {missing_totalcharges} ({missing_totalcharges/len(df)*100:.2f}%)")

if missing_totalcharges > 0:
    # Анализируем клиентов с пропусками
    missing_mask = df['TotalCharges'].isnull()
    print("\nХарактеристики клиентов с пропусками:")
    print(f"- Средний tenure: {df.loc[missing_mask, 'tenure'].mean():.1f} месяцев")
    print(f"- Средний MonthlyCharges: ${df.loc[missing_mask, 'MonthlyCharges'].mean():.2f}")
    print(f"- Отток: {df.loc[missing_mask, 'Churn'].mean()*100:.2f}%")
    
    # Проверяем гипотезу о новых клиентах
    tenure_zero = (df['tenure'] == 0).sum()
    print(f"\nКлиентов с tenure = 0: {tenure_zero}")
    print(f"Из них с пропусками в TotalCharges: {df.loc[df['tenure'] == 0, 'TotalCharges'].isnull().sum()}")
    
    # Заполняем пропуски: для tenure > 0 используем tenure * MonthlyCharges, для tenure = 0 ставим 0
    df['TotalCharges'] = df.apply(
        lambda row: row['tenure'] * row['MonthlyCharges'] if pd.isnull(row['TotalCharges']) and row['tenure'] > 0 
        else 0 if pd.isnull(row['TotalCharges']) and row['tenure'] == 0 
        else row['TotalCharges'], 
        axis=1
    )
    
    print(f"\nПропусков после обработки: {df['TotalCharges'].isnull().sum()}")

# 8.2. Создание производных признаков
print("\n8.2. Создание производных признаков:")

# Признак "Имеет интернет"
df['HasInternet'] = (df['InternetService'] != 'No').astype(int)

# Признак "Количество онлайн-сервисов"
online_services = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 
                   'TechSupport', 'StreamingTV', 'StreamingMovies']
df['OnlineServicesCount'] = 0
for service in online_services:
    df['OnlineServicesCount'] += (df[service] == 'Yes').astype(int)

# Признак "Имеет автоматические платежи"
df['HasAutoPayment'] = df['PaymentMethod'].apply(
    lambda x: 1 if isinstance(x, str) and ('automatic' in x.lower() or 'bank transfer' in x.lower()) else 0
)

# Признак "Средние расходы в месяц" (с обработкой деления на 0)
df['AvgMonthlySpending'] = df.apply(
    lambda row: row['TotalCharges'] / row['tenure'] if row['tenure'] > 0 else row['MonthlyCharges'], 
    axis=1
)

# Признак "Категория времени обслуживания"
def tenure_category(tenure):
    if tenure == 0:
        return 'Новый (0 мес)'
    elif tenure <= 3:
        return '0-3 месяца'
    elif tenure <= 6:
        return '4-6 месяцев'
    elif tenure <= 12:
        return '7-12 месяцев'
    elif tenure <= 24:
        return '1-2 года'
    elif tenure <= 36:
        return '2-3 года'
    elif tenure <= 48:
        return '3-4 года'
    else:
        return 'Более 4 лет'

df['TenureCategory'] = df['tenure'].apply(tenure_category)

# Признак "Высокие ежемесячные платежи" (выше медианы)
median_charges = df['MonthlyCharges'].median()
df['HighMonthlyCharges'] = (df['MonthlyCharges'] > median_charges).astype(int)

print(f"Создано 7 новых признаков:")
print("1. HasInternet - наличие интернет-услуг")
print("2. OnlineServicesCount - количество онлайн-сервисов")
print("3. HasAutoPayment - автоматические платежи")
print("4. AvgMonthlySpending - средние расходы в месяц")
print("5. TenureCategory - категория времени обслуживания")
print("6. HighMonthlyCharges - высокие ежемесячные платежи")
print("7. TenureGroup - группа времени обслуживания (для анализа)")

# 8.3. Проверка новых признаков
print("\n8.3. Проверка новых признаков:")

print("\nОтток по TenureCategory:")
tenure_churn = df.groupby('TenureCategory')['Churn'].mean() * 100
for category in sorted(tenure_churn.index, key=lambda x: tenure_churn[x], reverse=True):
    print(f"{category:<15}: {tenure_churn[category]:.1f}%")

print("\nОтток по наличию автоматических платежей:")
auto_churn = df.groupby('HasAutoPayment')['Churn'].mean() * 100
for has_auto, churn_rate in auto_churn.items():
    status = "С автооплатой" if has_auto == 1 else "Без автооплаты"
    print(f"{status:<15}: {churn_rate:.1f}%")

print("\nОтток по количеству онлайн-сервисов:")
services_churn = df.groupby('OnlineServicesCount')['Churn'].mean() * 100
for count, churn_rate in services_churn.items():
    print(f"{count} сервисов{' '*(12-len(str(count)))}: {churn_rate:.1f}%")

# 9. Статистическая проверка гипотез
print("\n" + "=" * 80)
print("9. СТАТИСТИЧЕСКАЯ ПРОВЕРКА ГИПОТЕЗ")
print("=" * 80)

# Гипотеза 1: Клиенты с месячным контрактом имеют больший отток
print("\nГипотеза 1: Клиенты с помесячным контрактом имеют больший отток")

# Создаем таблицу сопряженности
contingency_table = pd.crosstab(df['Contract'] == 'Month-to-month', df['Churn'])
print("Таблица сопряженности:")
print(contingency_table)

# Тест хи-квадрат
chi2, p_value, dof, expected = chi2_contingency(contingency_table)
print(f"\nТест хи-квадрат:")
print(f"Хи-квадрат: {chi2:.4f}")
print(f"p-значение: {p_value:.6f}")
print(f"Степени свободы: {dof}")

if p_value < 0.05:
    # Рассчитываем отношение шансов (odds ratio)
    odds_ratio = (contingency_table.loc[True, 1] / contingency_table.loc[True, 0]) / \
                 (contingency_table.loc[False, 1] / contingency_table.loc[False, 0])
    print(f"Отношение шансов: {odds_ratio:.3f}")
    print("✓ Гипотеза подтверждена: разница статистически значима (p < 0.05)")
    print(f"  Клиенты с месячным контрактом уходят в {odds_ratio:.1f} раз чаще")
else:
    print("✗ Гипотеза не подтверждена: разница не статистически значима")

# Гипотеза 2: Клиенты с автоматическими платежами имеют меньший отток
print("\n" + "-" * 60)
print("Гипотеза 2: Клиенты с автоматическими платежами имеют меньший отток")

contingency_table = pd.crosstab(df['HasAutoPayment'], df['Churn'])
print("Таблица сопряженности:")
print(contingency_table)

chi2, p_value, dof, expected = chi2_contingency(contingency_table)
print(f"\nТест хи-квадрат:")
print(f"Хи-квадрат: {chi2:.4f}")
print(f"p-значение: {p_value:.6f}")

if p_value < 0.05:
    odds_ratio = (contingency_table.loc[1, 1] / contingency_table.loc[1, 0]) / \
                 (contingency_table.loc[0, 1] / contingency_table.loc[0, 0])
    print(f"Отношение шансов: {odds_ratio:.3f}")
    if odds_ratio < 1:
        print("✓ Гипотеза подтверждена: клиенты с автооплатой уходят реже (p < 0.05)")
        print(f"  Риск оттока снижается в {1/odds_ratio:.1f} раз")
    else:
        print("✗ Гипотеза не подтверждена: клиенты с автооплатой уходят чаще")
else:
    print("✗ Гипотеза не подтверждена: разница не статистически значима")

# Гипотеза 3: Новые клиенты (tenure < 12 месяцев) имеют больший отток
print("\n" + "-" * 60)
print("Гипотеза 3: Новые клиенты (менее 12 месяцев) имеют больший отток")

# Создаем бинарный признак "новый клиент"
df['IsNewCustomer'] = (df['tenure'] < 12).astype(int)

contingency_table = pd.crosstab(df['IsNewCustomer'], df['Churn'])
print("Таблица сопряженности:")
print(contingency_table)

chi2, p_value, dof, expected = chi2_contingency(contingency_table)
print(f"\nТест хи-квадрат:")
print(f"Хи-квадрат: {chi2:.4f}")
print(f"p-значение: {p_value:.6f}")

if p_value < 0.05:
    odds_ratio = (contingency_table.loc[1, 1] / contingency_table.loc[1, 0]) / \
                 (contingency_table.loc[0, 1] / contingency_table.loc[0, 0])
    print(f"Отношение шансов: {odds_ratio:.3f}")
    if odds_ratio > 1:
        print("✓ Гипотеза подтверждена: новые клиенты уходят чаще (p < 0.05)")
        print(f"  Новые клиенты уходят в {odds_ratio:.1f} раз чаще")
    else:
        print("✗ Гипотеза не подтверждена: новые клиенты уходят реже")
else:
    print("✗ Гипотеза не подтверждена: разница не статистически значима")

# Гипотеза 4: Клиенты с оптоволоконным интернетом имеют больший отток
print("\n" + "-" * 60)
print("Гипотеза 4: Клиенты с оптоволоконным интернетом имеют больший отток")

if 'InternetService' in df.columns:
    df['HasFiberOptic'] = (df['InternetService'] == 'Fiber optic').astype(int)
    contingency_table = pd.crosstab(df['HasFiberOptic'], df['Churn'])
    print("Таблица сопряженности:")
    print(contingency_table)
    
    chi2, p_value, dof, expected = chi2_contingency(contingency_table)
    print(f"\nТест хи-квадрат:")
    print(f"Хи-квадрат: {chi2:.4f}")
    print(f"p-значение: {p_value:.6f}")
    
    if p_value < 0.05:
        odds_ratio = (contingency_table.loc[1, 1] / contingency_table.loc[1, 0]) / \
                     (contingency_table.loc[0, 1] / contingency_table.loc[0, 0])
        print(f"Отношение шансов: {odds_ratio:.3f}")
        if odds_ratio > 1:
            print("✓ Гипотеза подтверждена: клиенты с оптоволокном уходят чаще (p < 0.05)")
            print(f"  Клиенты с оптоволокном уходят в {odds_ratio:.1f} раз чаще")
        else:
            print("✗ Гипотеза не подтверждена: клиенты с оптоволокном уходят реже")
    else:
        print("✗ Гипотеза не подтверждена: разница не статистически значима")

# 10. Визуализация статистических результатов (АЛЬТЕРНАТИВНАЯ ВЕРСИЯ)
print("\n" + "=" * 80)
print("10. ВИЗУАЛИЗАЦИЯ СТАТИСТИЧЕСКИХ РЕЗУЛЬТАТОВ")
print("=" * 80)

def create_hypothesis_plot():
    """Создает и возвращает график статистических гипотез"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Статистическая проверка гипотез', fontsize=16, fontweight='bold')
    
    # Подготовка данных
    # 1. Контракты
    contract_data = df.groupby('Contract')['Churn'].mean() * 100
    month_rate = contract_data.get('Month-to-month', 0)
    year_rate = contract_data.get('One year', 0)
    
    # 2. Автоматические платежи
    if 'HasAutoPayment' not in df.columns:
        df['HasAutoPayment'] = df['PaymentMethod'].apply(
            lambda x: 1 if isinstance(x, str) and ('automatic' in x.lower() or 'bank transfer' in x.lower()) else 0
        )
    auto_data = df.groupby('HasAutoPayment')['Churn'].mean() * 100
    auto_no = auto_data.get(0, 0)
    auto_yes = auto_data.get(1, 0)
    
    # 3. Новые клиенты
    if 'IsNewCustomer' not in df.columns:
        df['IsNewCustomer'] = (df['tenure'] < 12).astype(int)
    new_data = df.groupby('IsNewCustomer')['Churn'].mean() * 100
    old_cust = new_data.get(0, 0)
    new_cust = new_data.get(1, 0)
    
    # 4. Оптоволокно
    if 'HasFiberOptic' not in df.columns and 'InternetService' in df.columns:
        df['HasFiberOptic'] = (df['InternetService'] == 'Fiber optic').astype(int)
    
    if 'HasFiberOptic' in df.columns and df['HasFiberOptic'].nunique() > 1:
        fiber_data = df.groupby('HasFiberOptic')['Churn'].mean() * 100
        fiber_no = fiber_data.get(0, 0)
        fiber_yes = fiber_data.get(1, 0)
    
    # График 1
    axes[0, 0].bar(['Месячный\nконтракт', 'Годовой\nконтракт'], 
                   [month_rate, year_rate], 
                   color=['lightcoral', 'lightgreen'])
    axes[0, 0].set_ylabel('Процент оттока (%)')
    axes[0, 0].set_title('Отток по типу контракта')
    for i, v in enumerate([month_rate, year_rate]):
        axes[0, 0].text(i, v + 0.5, f'{v:.1f}%', ha='center')
    
    # График 2
    axes[0, 1].bar(['Без автооплаты', 'С автооплатой'], 
                   [auto_no, auto_yes], 
                   color=['lightcoral', 'lightgreen'])
    axes[0, 1].set_ylabel('Процент оттока (%)')
    axes[0, 1].set_title('Отток по автоматическим платежам')
    for i, v in enumerate([auto_no, auto_yes]):
        axes[0, 1].text(i, v + 0.5, f'{v:.1f}%', ha='center')
    
    # График 3
    axes[1, 0].bar(['Старые клиенты\n(≥12 мес)', 'Новые клиенты\n(<12 мес)'], 
                   [old_cust, new_cust], 
                   color=['lightgreen', 'lightcoral'])
    axes[1, 0].set_ylabel('Процент оттока (%)')
    axes[1, 0].set_title('Отток по времени пользования')
    for i, v in enumerate([old_cust, new_cust]):
        axes[1, 0].text(i, v + 0.5, f'{v:.1f}%', ha='center')
    
    # График 4
    if 'HasFiberOptic' in df.columns and df['HasFiberOptic'].nunique() > 1:
        axes[1, 1].bar(['Без оптоволокна', 'С оптоволокном'], 
                       [fiber_no, fiber_yes], 
                       color=['lightgreen', 'lightcoral'])
        axes[1, 1].set_ylabel('Процент оттока (%)')
        axes[1, 1].set_title('Отток по типу интернет-сервиса')
        for i, v in enumerate([fiber_no, fiber_yes]):
            axes[1, 1].text(i, v + 0.5, f'{v:.1f}%', ha='center')
    else:
        axes[1, 1].text(0.5, 0.5, 'Данные по оптоволокну\nнедоступны', 
                        ha='center', va='center', transform=axes[1, 1].transAxes)
        axes[1, 1].set_title('Отток по типу интернет-сервиса')
    
    plt.tight_layout()
    return fig

# Создаем и сохраняем график
fig_hypothesis = create_hypothesis_plot()
save_figure(fig_hypothesis, '04_statistical_hypothesis_testing.png', 'hypothesis')

# Создаем новый график для отображения
fig_hypothesis_display = create_hypothesis_plot()
plt.show()


# 11. Итоговые выводы и рекомендации
print("\n" + "=" * 80)
print("10. ИТОГОВЫЕ ВЫВОДЫ И РЕКОМЕНДАЦИИ")
print("=" * 80)

print("""
КЛЮЧЕВЫЕ ВЫВОДЫ НА ОСНОВЕ EDA:

1. ПРОФИЛЬ КЛИЕНТОВ С ВЫСОКИМ РИСКОМ ОТТОКА:
   • Месячный контракт (отток: {monthly_churn:.1f}% vs {yearly_churn:.1f}% для годовых)
   • Новые клиенты (<12 месяцев, отток: {new_churn:.1f}%)
   • Оптоволоконный интернет (отток: {fiber_churn:.1f}%)
   • Высокие ежемесячные платежи (верхний квартиль: {high_charges_churn:.1f}%)
   • Отсутствие автоматических платежей (отток: {no_auto_churn:.1f}%)

2. ПРОФИЛЬ ЛОЯЛЬНЫХ КЛИЕНТОВ:
   • Долгосрочные контракты (2+ года)
   • Время обслуживания > 2 лет (отток: {old_churn:.1f}%)
   • Наличие автоматических платежей (отток: {auto_churn:.1f}%)
   • Несколько онлайн-сервисов (3+ услуг)

СТАТИСТИЧЕСКИ ЗНАЧИМЫЕ ФАКТОРЫ (p < 0.05):
""".format(
    monthly_churn=df[df['Contract'] == 'Month-to-month']['Churn'].mean() * 100,
    yearly_churn=df[df['Contract'] == 'One year']['Churn'].mean() * 100,
    new_churn=df[df['tenure'] < 12]['Churn'].mean() * 100,
    fiber_churn=df[df['InternetService'] == 'Fiber optic']['Churn'].mean() * 100 if 'InternetService' in df.columns else 0,
    high_charges_churn=df[df['MonthlyCharges'] > df['MonthlyCharges'].quantile(0.75)]['Churn'].mean() * 100,
    no_auto_churn=df[df['HasAutoPayment'] == 0]['Churn'].mean() * 100,
    old_churn=df[df['tenure'] >= 24]['Churn'].mean() * 100,
    auto_churn=df[df['HasAutoPayment'] == 1]['Churn'].mean() * 100
))

# Выводим статистически значимые гипотезы
significant_factors = []
if 'Contract' in df.columns:
    contingency_table = pd.crosstab(df['Contract'] == 'Month-to-month', df['Churn'])
    chi2, p_value, _, _ = chi2_contingency(contingency_table)
    if p_value < 0.05:
        significant_factors.append("• Тип контракта (помесячный vs долгосрочный)")

if 'HasAutoPayment' in df.columns:
    contingency_table = pd.crosstab(df['HasAutoPayment'], df['Churn'])
    chi2, p_value, _, _ = chi2_contingency(contingency_table)
    if p_value < 0.05:
        significant_factors.append("• Автоматические платежи")

if 'IsNewCustomer' in df.columns:
    contingency_table = pd.crosstab(df['IsNewCustomer'], df['Churn'])
    chi2, p_value, _, _ = chi2_contingency(contingency_table)
    if p_value < 0.05:
        significant_factors.append("• Новые клиенты (<12 месяцев)")

if 'HasFiberOptic' in df.columns:
    contingency_table = pd.crosstab(df['HasFiberOptic'], df['Churn'])
    chi2, p_value, _, _ = chi2_contingency(contingency_table)
    if p_value < 0.05:
        significant_factors.append("• Оптоволоконный интернет")

for factor in significant_factors:
    print(factor)

print("""
РЕКОМЕНДАЦИИ ДЛЯ БИЗНЕСА:

1. СРОЧНЫЕ МЕРЫ:
   • Внедрить программу перевода клиентов с месячных на годовые контракты
   • Усилить поддержку новых клиентов в первые 12 месяцев
   • Продвигать автоматические платежи как способ экономии

2. СТРАТЕГИЧЕСКИЕ ИНИЦИАТИВЫ:
   • Сегментировать клиентов по риску оттока
   • Разработать персонализированные предложения для групп риска
   • Улучшить качество оптоволоконного интернета или пересмотреть тарифы

3. МОНИТОРИНГ:
   • Внедрить систему раннего предупреждения об оттоке
   • Регулярно отслеживать ключевые метрики оттока
   • Проводить A/B тестирование стратегий удержания

СЛЕДУЮЩИЕ ШАГИ ДЛЯ АНАЛИЗА:
   • Построение модели машинного обучения для прогнозирования оттока
   • Анализ экономического эффекта мер удержания
   • Исследование причин оттока клиентов с оптоволоконным интернетом
""")

# Дополнительные графики для анализа
print("\n" + "=" * 80)
print("СОЗДАНИЕ ДОПОЛНИТЕЛЬНЫХ ГРАФИКОВ")
print("=" * 80)

# График: Отток по категориям времени обслуживания
fig, ax = plt.subplots(figsize=(12, 6))
tenure_cat_churn = df.groupby('TenureCategory')['Churn'].mean().sort_index()
colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(tenure_cat_churn)))
bars = ax.bar(range(len(tenure_cat_churn)), tenure_cat_churn.values * 100, color=colors)
ax.set_xlabel('Категория времени обслуживания')
ax.set_ylabel('Процент оттока (%)')
ax.set_title('Отток по категориям времени обслуживания')
ax.set_xticks(range(len(tenure_cat_churn)))
ax.set_xticklabels(tenure_cat_churn.index, rotation=45, ha='right')
for i, (bar, rate) in enumerate(zip(bars, tenure_cat_churn.values * 100)):
    ax.text(i, bar.get_height() + 0.5, f'{rate:.1f}%', ha='center', fontsize=9)
plt.tight_layout()
save_figure(fig, '05_churn_by_tenure_category.png', 'eda')

# График: Отток по количеству онлайн-сервисов
fig, ax = plt.subplots(figsize=(10, 6))
services_churn = df.groupby('OnlineServicesCount')['Churn'].mean().sort_index()
colors = plt.cm.Blues(np.linspace(0.3, 0.9, len(services_churn)))
bars = ax.bar(services_churn.index, services_churn.values * 100, color=colors)
ax.set_xlabel('Количество онлайн-сервисов')
ax.set_ylabel('Процент оттока (%)')
ax.set_title('Зависимость оттока от количества онлайн-сервисов')
for i, (bar, rate) in enumerate(zip(bars, services_churn.values * 100)):
    ax.text(i, bar.get_height() + 0.5, f'{rate:.1f}%', ha='center')
plt.tight_layout()
save_figure(fig, '06_churn_by_online_services.png', 'eda')

# График: Scatter plot - Tenure vs MonthlyCharges с цветом по оттоку
fig, ax = plt.subplots(figsize=(12, 8))
scatter = ax.scatter(df['tenure'], df['MonthlyCharges'], 
                     c=df['Churn'], cmap='coolwarm', alpha=0.6, s=30)
ax.set_xlabel('Время обслуживания (месяцы)')
ax.set_ylabel('Ежемесячные платежи ($)')
ax.set_title('Зависимость между временем обслуживания и ежемесячными платежами')
plt.colorbar(scatter, label='Отток (0=нет, 1=да)')
plt.tight_layout()
save_figure(fig, '07_scatter_tenure_vs_charges.png', 'eda')


# Сохраняем обработанные данные
df_processed = df.copy()
print(f"\nОбработанный датасет сохранен в df_processed")
print(f"Размер: {df_processed.shape[0]} строк, {df_processed.shape[1]} столбцов")
print(f"Количество числовых признаков: {len(df_processed.select_dtypes(include=[np.number]).columns)}")
print(f"Количество категориальных признаков: {len(df_processed.select_dtypes(include=['object']).columns)}")

# Сохраняем в файл
df_processed.to_csv('data/processed/customer_churn_processed.csv', index=False)
print("Данные сохранены в файл 'customer_churn_processed.csv'")
