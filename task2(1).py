import pandas as pd
import matplotlib.pyplot as plt

# T2-1: load preprocessed dataset and show basic info
df = pd.read_csv('smartphone_battery_cleaned.csv')

print('dimensionality (rows, cols):', df.shape)
print('\ndata types and structure:')
print(df.info())
print('\nstatistical summary:')
print(df.describe())

# T2-2: count devices whose signal is not good
# after encoding: Good=2, so not good means value < 2
not_good_signal_count = (df['signal_strength_avg'] < 2).sum()
print('\nnumber of devices with signal strength not good:', not_good_signal_count)

# T2-3: visualise distribtion of fast_charging_usage_percent
plt.figure(figsize=(8, 5))
plt.hist(df['fast_charging_usage_percent'], bins=20, color='steelblue', edgecolor='white')
plt.title('distribution of fast charging usage percent')
plt.xlabel('fast charging usage percent (%)')
plt.ylabel('number of devices')
plt.tight_layout()
plt.savefig('t2_3_fast_charging_distribution.png', dpi=150)
plt.show()
print('plot saved: t2_3_fast_charging_distribution.png')

# T2-4: count devices per battery capacity and visualise
capacity_counts = df['battery_capacity_mah'].value_counts().sort_index()
print('\ndevice count per battery capacity:')
print(capacity_counts)

plt.figure(figsize=(8, 5))
plt.bar(capacity_counts.index.astype(str), capacity_counts.values, color='steelblue', edgecolor='white')
plt.title('number of devices by battery capacity')
plt.xlabel('battery capacity (mAh)')
plt.ylabel('number of devices')
plt.tight_layout()
plt.savefig('t2_4_battery_capacity_count.png', dpi=150)
plt.show()
print('plot saved: t2_4_battery_capacity_count.png')

# T2-5: avg battery health per background app usage level
# decode labels back for readability: 0=Low, 1=Medium, 2=High
level_label_map = {0: 'Low', 1: 'Medium', 2: 'High'}
df['background_app_usage_label'] = df['background_app_usage_level'].map(level_label_map)

avg_health = df.groupby('background_app_usage_label')['current_battery_health_percent'].mean()
# sort by Low, Medium, High order
avg_health = avg_health.reindex(['Low', 'Medium', 'High'])

print('\naverage battery health by background app usage level:')
print(avg_health)

plt.figure(figsize=(8, 5))
plt.bar(avg_health.index, avg_health.values, color=['#5aaa5a', '#f0a030', '#e05050'], edgecolor='white')
plt.title('average battery health by background app usage level')
plt.xlabel('background app usage level')
plt.ylabel('average battery health (%)')
plt.ylim(0, 100)
for i, value in enumerate(avg_health.values):
    plt.text(i, value + 1, f'{value:.2f}%', ha='center', fontsize=10)
plt.tight_layout()
plt.savefig('t2_5_avg_health_by_usage_level.png', dpi=150)
plt.show()
print('plot saved: t2_5_avg_health_by_usage_level.png')
