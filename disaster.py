import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

print("Train shape:", train.shape)
print("Test shape:", test.shape)
print("\nFirst 5 rows:")
print(train.head())
print("\nColumns:", train.columns.tolist())
print("\nMissing values:")
print(train.isnull().sum())
print("\nTarget distribution:")
print(train['target'].value_counts())


# Plot target distribution
plt.figure(figsize=(8, 5))
plt.bar(['Not Disaster (0)', 'Real Disaster (1)'],
        train['target'].value_counts(),
        color=['skyblue', 'red'])
plt.title('Tweet Distribution')
plt.ylabel('Count')
plt.grid(True)
plt.tight_layout()
plt.savefig('distribution.png')
plt.show()

# Plot tweet length distribution
train['length'] = train['text'].apply(len)
plt.figure(figsize=(10, 5))
plt.hist(train[train['target']==0]['length'],
         bins=50, alpha=0.5, color='skyblue', label='Not Disaster')
plt.hist(train[train['target']==1]['length'],
         bins=50, alpha=0.5, color='red', label='Real Disaster')
plt.title('Tweet Length Distribution')
plt.xlabel('Length')
plt.ylabel('Count')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('length_distribution.png')
plt.show()

print("Average length - Not Disaster:", 
      train[train['target']==0]['length'].mean().round(1))
print("Average length - Real Disaster:", 
      train[train['target']==1]['length'].mean().round(1))

