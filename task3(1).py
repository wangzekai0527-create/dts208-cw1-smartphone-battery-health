import pandas as pd
import numpy as np
import time
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

# load cleaned dataset from task1
df = pd.read_csv('smartphone_battery_cleaned.csv')

# T3-1: create battery_health_level column based on current_battery_health_percent
def assign_health_level(value):
    if value < 50:
        return 'Change Device'
    elif value < 80:
        return 'Replace Battery'
    else:
        return 'Keep Using'

df['battery_health_level'] = df['current_battery_health_percent'].apply(assign_health_level)

print('battery_health_level distribution:')
print(df['battery_health_level'].value_counts())

# T3-2: select 5 features, normalise, train random forest, show accuracy and F1
# chose features that are likely to affect battery health based on domain knowledge
selected_features = [
    'device_age_months',
    'avg_battery_temp_celsius',
    'avg_charging_cycles_per_week',
    'fast_charging_usage_percent',
    'thermal_stress_index'
]

X = df[selected_features].copy()
y = df['battery_health_level'].copy()

# normalise features using min-max scaling
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# encode target labels to numbers for sklearn
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# print encoding mapping so it's clear which number maps to which label
print('\nlabel encoding mapping:')
for label, code in zip(label_encoder.classes_, range(len(label_encoder.classes_))):
    print(f'  {label} -> {code}')

# split into train and test set (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# train random forest model with default params
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted')
recall = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')

print('\nT3-2 results (5 selected features, random forest):')
print(f'  accuracy:  {accuracy:.4f}')
print(f'  precision: {precision:.4f}')
print(f'  recall:    {recall:.4f}')
print(f'  F1-score:  {f1:.4f}')

# T3-3: k-fold cross validation (k=5), record metrics and running time
kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = ['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted']

start_time = time.time()
cv_results = cross_validate(model, X_scaled, y_encoded, cv=kfold, scoring=scoring)
end_time = time.time()

total_time = end_time - start_time

# print per-fold scores to analyse stability across folds
print('\nT3-3 per-fold scores:')
for fold_index in range(5):
    print(f'  fold {fold_index + 1}: '
          f'acc={cv_results["test_accuracy"][fold_index]:.4f}  '
          f'prec={cv_results["test_precision_weighted"][fold_index]:.4f}  '
          f'rec={cv_results["test_recall_weighted"][fold_index]:.4f}  '
          f'f1={cv_results["test_f1_weighted"][fold_index]:.4f}')

# print mean and std to show consistency of the model
print('\nT3-3 summary (mean +/- std):')
print(f'  accuracy:  {cv_results["test_accuracy"].mean():.4f} +/- {cv_results["test_accuracy"].std():.4f}')
print(f'  precision: {cv_results["test_precision_weighted"].mean():.4f} +/- {cv_results["test_precision_weighted"].std():.4f}')
print(f'  recall:    {cv_results["test_recall_weighted"].mean():.4f} +/- {cv_results["test_recall_weighted"].std():.4f}')
print(f'  F1-score:  {cv_results["test_f1_weighted"].mean():.4f} +/- {cv_results["test_f1_weighted"].std():.4f}')
print(f'  running time: {total_time:.4f} seconds')

# T3-4 part 1: feature selection using feature importance
# use all available features to rank importance first
all_features = [col for col in df.columns if col not in ['current_battery_health_percent', 'battery_health_level']]

X_all = df[all_features].copy()
X_all_scaled = MinMaxScaler().fit_transform(X_all)

# train a model on all features to get importance ranking
rf_all = RandomForestClassifier(n_estimators=100, random_state=42)
rf_all.fit(X_all_scaled, y_encoded)

importances = rf_all.feature_importances_
feature_importance = pd.DataFrame({
    'feature': all_features,
    'importance': importances
}).sort_values('importance', ascending=False)

print('\nT3-4 feature importance ranking:')
print(feature_importance.to_string(index=False))

# plot feature importance
plt.figure(figsize=(10, 5))
plt.barh(feature_importance['feature'][::-1], feature_importance['importance'][::-1], color='steelblue')
plt.title('feature importance ranking')
plt.xlabel('importance')
plt.tight_layout()
plt.savefig('t3_4_feature_importance.png', dpi=150)
plt.show()
print('plot saved: t3_4_feature_importance.png')

# try different number of top features and compare performance
feature_counts = [3, 4, 5, 6, 7, 8, 10, len(all_features)]
ranked_features = feature_importance['feature'].tolist()

feat_results = {
    'num_features': [],
    'accuracy': [],
    'precision': [],
    'recall': [],
    'f1': [],
    'time': []
}

print('\nT3-4 part 1: comparing different number of top features...')
for k in feature_counts:
    top_k = ranked_features[:k]
    X_k = df[top_k].copy()
    X_k_scaled = MinMaxScaler().fit_transform(X_k)

    rf_k = RandomForestClassifier(n_estimators=100, random_state=42)
    t_start = time.time()
    cv_res = cross_validate(rf_k, X_k_scaled, y_encoded, cv=kfold, scoring=scoring)
    t_end = time.time()

    feat_results['num_features'].append(k)
    feat_results['accuracy'].append(cv_res['test_accuracy'].mean())
    feat_results['precision'].append(cv_res['test_precision_weighted'].mean())
    feat_results['recall'].append(cv_res['test_recall_weighted'].mean())
    feat_results['f1'].append(cv_res['test_f1_weighted'].mean())
    feat_results['time'].append(t_end - t_start)

    print(f'  top {k:2d} features | acc={feat_results["accuracy"][-1]:.4f} | '
          f'f1={feat_results["f1"][-1]:.4f} | time={feat_results["time"][-1]:.2f}s')

# find best number of features
best_feat_idx = feat_results['f1'].index(max(feat_results['f1']))
best_k = feat_results['num_features'][best_feat_idx]
best_features = ranked_features[:best_k]
print(f'\nbest number of features: {best_k} (F1={max(feat_results["f1"]):.4f})')
print(f'best features: {best_features}')

# plot feature selection results
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
fig.suptitle('model performance vs number of features', fontsize=13)

x_vals = feat_results['num_features']

axes[0, 0].plot(x_vals, feat_results['accuracy'], marker='o', color='steelblue')
axes[0, 0].set_title('accuracy')
axes[0, 0].set_xlabel('number of features')
axes[0, 0].set_ylabel('score')

axes[0, 1].plot(x_vals, feat_results['precision'], marker='o', color='darkorange')
axes[0, 1].set_title('precision')
axes[0, 1].set_xlabel('number of features')
axes[0, 1].set_ylabel('score')

axes[0, 2].plot(x_vals, feat_results['recall'], marker='o', color='seagreen')
axes[0, 2].set_title('recall')
axes[0, 2].set_xlabel('number of features')
axes[0, 2].set_ylabel('score')

axes[1, 0].plot(x_vals, feat_results['f1'], marker='o', color='mediumpurple')
axes[1, 0].set_title('F1-score')
axes[1, 0].set_xlabel('number of features')
axes[1, 0].set_ylabel('score')

axes[1, 1].plot(x_vals, feat_results['time'], marker='o', color='tomato')
axes[1, 1].set_title('running time')
axes[1, 1].set_xlabel('number of features')
axes[1, 1].set_ylabel('seconds')

axes[1, 2].axis('off')

plt.tight_layout()
plt.savefig('t3_4_feature_selection.png', dpi=150)
plt.show()
print('plot saved: t3_4_feature_selection.png')

# T3-4 part 2: tune n_estimators with the best features
X_best = df[best_features].copy()
X_best_scaled = MinMaxScaler().fit_transform(X_best)

n_estimator_values = [10, 30, 50, 80, 100, 150, 200]

tune_results = {
    'n_estimators': [],
    'accuracy': [],
    'precision': [],
    'recall': [],
    'f1': [],
    'time': []
}

print('\nT3-4 part 2: tuning n_estimators with best features...')
for n in n_estimator_values:
    tuned_model = RandomForestClassifier(n_estimators=n, random_state=42)
    t_start = time.time()
    cv_res = cross_validate(tuned_model, X_best_scaled, y_encoded, cv=kfold, scoring=scoring)
    t_end = time.time()

    tune_results['n_estimators'].append(n)
    tune_results['accuracy'].append(cv_res['test_accuracy'].mean())
    tune_results['precision'].append(cv_res['test_precision_weighted'].mean())
    tune_results['recall'].append(cv_res['test_recall_weighted'].mean())
    tune_results['f1'].append(cv_res['test_f1_weighted'].mean())
    tune_results['time'].append(t_end - t_start)

    print(f'  n_estimators={n:3d} | acc={tune_results["accuracy"][-1]:.4f} | '
          f'f1={tune_results["f1"][-1]:.4f} | time={tune_results["time"][-1]:.2f}s')

# plot parameter tuning results
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
fig.suptitle('model performance vs n_estimators (with best features)', fontsize=13)

x_vals = tune_results['n_estimators']

axes[0, 0].plot(x_vals, tune_results['accuracy'], marker='o', color='steelblue')
axes[0, 0].set_title('accuracy')
axes[0, 0].set_xlabel('n_estimators')
axes[0, 0].set_ylabel('score')

axes[0, 1].plot(x_vals, tune_results['precision'], marker='o', color='darkorange')
axes[0, 1].set_title('precision')
axes[0, 1].set_xlabel('n_estimators')
axes[0, 1].set_ylabel('score')

axes[0, 2].plot(x_vals, tune_results['recall'], marker='o', color='seagreen')
axes[0, 2].set_title('recall')
axes[0, 2].set_xlabel('n_estimators')
axes[0, 2].set_ylabel('score')

axes[1, 0].plot(x_vals, tune_results['f1'], marker='o', color='mediumpurple')
axes[1, 0].set_title('F1-score')
axes[1, 0].set_xlabel('n_estimators')
axes[1, 0].set_ylabel('score')

axes[1, 1].plot(x_vals, tune_results['time'], marker='o', color='tomato')
axes[1, 1].set_title('running time')
axes[1, 1].set_xlabel('n_estimators')
axes[1, 1].set_ylabel('seconds')

axes[1, 2].axis('off')

plt.tight_layout()
plt.savefig('t3_4_tuning_results.png', dpi=150)
plt.show()
print('plot saved: t3_4_tuning_results.png')

# find the best n_estimators based on f1
best_n_idx = tune_results['f1'].index(max(tune_results['f1']))
best_n = tune_results['n_estimators'][best_n_idx]
print(f'\nbest n_estimators: {best_n} (F1={max(tune_results["f1"]):.4f})')
print(f'optimal model: random forest with {best_k} features and n_estimators={best_n}')
