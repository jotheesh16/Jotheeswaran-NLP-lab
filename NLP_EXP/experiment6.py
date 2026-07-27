import nltk
from nltk.tokenize import word_tokenize
from sklearn.metrics import precision_score, recall_score, f1_score

# Download required data
nltk.download('punkt')
nltk.download('punkt_tab')

# Relation keywords
keywords = ["treats", "reduces", "controls", "helps"]

# Get input from user
sentence = input("Enter biomedical sentence: ")
actual = int(input("Actual Relation (1/0): "))

# Tokenize sentence
tokens = word_tokenize(sentence.lower())

print("\nTokens:")
print(tokens)

# Rule-based relation prediction
predicted = 0
for word in tokens:
    if word in keywords:
        predicted = 1

print("\nPredicted Relation:", predicted)

# Evaluation
y_true = [actual]
y_pred = [predicted]

precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)

print("Precision:", precision)
print("Recall:", recall)
print("F1-Score:", f1)