import pandas as pd
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
import time

consumption = pd.read_csv('/home/ubuntu/fao_data/consumption_user.csv', low_memory=False)
subject = pd.read_csv('/home/ubuntu/fao_data/subject_user.csv', low_memory=False)

print("Consumption dataset shape:", consumption.shape)
print("Subject dataset shape:", subject.shape)

# Check for missing values in key columns
print("\nMissing values in consumption:")
print(consumption[['SUBJECT', 'INGREDIENT_ENG', 'FOODEX2_INGR_DESCR']].isnull().sum())

print("\nUnique Meal Names:", consumption['MEAL_NAME'].unique())

# Create transactions: Subject + Survey Day + Meal Name
transactions = consumption.groupby(['SUBJECT', 'SURVEY_DAY', 'MEAL_NAME'])['FOODEX2_INGR_DESCR'].apply(list).reset_index()
print("\nNumber of transactions (Subject-Day-Meal):", len(transactions))
print("Sample transaction:", transactions['FOODEX2_INGR_DESCR'].iloc[0])

top_items = consumption['FOODEX2_INGR_DESCR'].value_counts().head(10)
print("\nTop 10 most consumed food items:")
print(top_items)

avg_items = transactions['FOODEX2_INGR_DESCR'].apply(len).mean()
print("\nAverage items per transaction:", avg_items)

consumption = pd.read_csv('/home/ubuntu/fao_data/consumption_user.csv', low_memory=False)
subject = pd.read_csv('/home/ubuntu/fao_data/subject_user.csv', low_memory=False)

# 1. Data Cleaning
consumption = consumption.dropna(subset=['FOODEX2_INGR_DESCR'])

subject_stats = subject.describe(include='all')
print("Subject Statistics:\n", subject_stats)

plt.figure(figsize=(10, 6))
sns.histplot(subject['AGE_YEAR'], bins=20, kde=True)
plt.title('Age Distribution of Subjects')
plt.xlabel('Age')
plt.ylabel('Frequency')
plt.savefig('/home/ubuntu/age_distribution.png')

gender_counts = subject['SEX'].value_counts()
print("\nGender counts (1=Male, 2=Female):\n", gender_counts)

top_20_items = consumption['FOODEX2_INGR_DESCR'].value_counts().head(20)
plt.figure(figsize=(12, 8))
top_20_items.plot(kind='barh')
plt.title('Top 20 Most Consumed Food Items')
plt.xlabel('Count')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('/home/ubuntu/top_food_items.png')

# 2. Meal Analysis
meal_counts = consumption['MEAL_NAME'].value_counts()
print("\nMeal counts:\n", meal_counts)

# 3. Prepare data for Association Rules
transactions_df = consumption.groupby(['SUBJECT', 'SURVEY_DAY', 'MEAL_NAME'])['FOODEX2_INGR_DESCR'].apply(lambda x: list(set(x))).reset_index()
transactions_list = transactions_df['FOODEX2_INGR_DESCR'].tolist()

with open('/home/ubuntu/transactions.json', 'w') as f:
    json.dump(transactions_list, f)

print(f"\nTotal transactions created: {len(transactions_list)}")
print("Average items per transaction:", sum(len(t) for t in transactions_list) / len(transactions_list))
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules
from mlxtend.preprocessing import TransactionEncoder

with open('/home/ubuntu/transactions.json', 'r') as f:
    transactions = json.load(f)

te = TransactionEncoder()
te_ary = te.fit(transactions).transform(transactions)
df = pd.DataFrame(te_ary, columns=te.columns_)

min_support = 0.05
min_confidence = 0.5

# 1. Apriori Algorithm
print(f"Running Apriori with min_support={min_support}...")
start_time = time.time()
frequent_itemsets_apriori = apriori(df, min_support=min_support, use_colnames=True)
apriori_time = time.time() - start_time
print(f"Apriori finished in {apriori_time:.4f} seconds.")

# 2. FP-Growth Algorithm
print(f"\nRunning FP-Growth with min_support={min_support}...")
start_time = time.time()
frequent_itemsets_fpgrowth = fpgrowth(df, min_support=min_support, use_colnames=True)
fpgrowth_time = time.time() - start_time
print(f"FP-Growth finished in {fpgrowth_time:.4f} seconds.")

# 3. Generate Association Rules from FP-Growth results
rules = association_rules(frequent_itemsets_fpgrowth, metric="confidence", min_threshold=min_confidence)
rules = rules.sort_values(by='lift', ascending=False)

comparison = {
    "apriori_time": apriori_time,
    "fpgrowth_time": fpgrowth_time,
    "num_frequent_itemsets": len(frequent_itemsets_fpgrowth),
    "num_rules": len(rules)
}

with open('/home/ubuntu/comparison_results.json', 'w') as f:
    json.dump(comparison, f)

rules.to_csv('/home/ubuntu/association_rules.csv', index=False)

print("\nTop 10 Association Rules:")
print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].head(10))

# Performance comparison table for the report
performance_df = pd.DataFrame({
    "Algorithm": ["Apriori", "FP-Growth"],
    "Execution Time (s)": [apriori_time, fpgrowth_time],
    "Frequent Itemsets": [len(frequent_itemsets_apriori), len(frequent_itemsets_fpgrowth)]
})
performance_df.to_csv('/home/ubuntu/performance_comparison.csv', index=False)