from common import load_raw

df = load_raw()

print(df.shape)
print(df['Class'].value_counts())
print(df['Class'].value_counts(normalize=True))
print(df.isnull().sum())
print(df.info())
