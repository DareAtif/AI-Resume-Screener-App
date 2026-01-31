import pandas as pd
import pickle 
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# load dataset
data =  pd.read_csv(r"D:\resume-screener-ai\data\resume_dataset.csv")

data.columns = ["resume_text",'role']

# Remove blank rows
data = data[data['resume_text'].str.strip() != ""]
data = data[data['role'].str.strip() != ""]

print("Data cleaned. Rows:",len(data))



# data = data.dropna()
X = data['resume_text']
y = data['role']



# convert text to number using TF-IDF
vectorizer = TfidfVectorizer(stop_words="english")
X_vec = vectorizer.fit_transform(X)

# Train-test split
X_train,X_test,y_train,y_test = train_test_split(X_vec,y,test_size=0.2,random_state=42)

# Train model
model = LogisticRegression()
model.fit(X_train,y_train)

# Evaluate
pred = model.predict(X_test)
print("Model_Accuracy: ",accuracy_score(y_test,pred))

# create folder if not exists
os.makedirs("models",exist_ok=True)

# Save model and vecorizer
pickle.dump(model,open("model.pkl", "wb"))
pickle.dump(vectorizer,open("vectorizer.pkl", "wb"))

print("Model and Vectorizer saved successfully!")