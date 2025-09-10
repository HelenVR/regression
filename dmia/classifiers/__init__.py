from logistic_regression import LogisticRegression
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

csv_path = '/home/helen/PycharmProjects/learning9/data/train.csv'

df = pd.read_csv(csv_path)

print(df.head())

text_column = 'Reviews_Summary'
target_column = 'Prediction'

texts = df[text_column].fillna('')

y = df[target_column]

vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(texts)

model = LogisticRegression()

model.train(X, y, learning_rate=1e-2, num_iters=500, verbose=True)

y_pred = model.predict(X)

accuracy = np.mean(y_pred == y)
print(f"Accuracy on train data: {accuracy:.4f}")
