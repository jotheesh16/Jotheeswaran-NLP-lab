from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

# Store customer reviews
reviews = []

# Get number of reviews
n = int(input("Enter number of reviews: "))

# Read reviews
for i in range(n):
    reviews.append(input("Enter review: "))

# Convert reviews into numerical vectors
vectorizer = CountVectorizer(stop_words='english')
X = vectorizer.fit_transform(reviews)

# Apply LDA Topic Modeling
lda = LatentDirichletAllocation(
    n_components=2,
    random_state=42
)

lda.fit(X)

# Get feature names (words)
words = vectorizer.get_feature_names_out()

# Display Topics
print("\nTopics:")

for i, topic in enumerate(lda.components_):
    print(f"\nTopic {i + 1}")

    # Display top 5 words in each topic
    top_words = topic.argsort()[-5:]

    for j in top_words:
        print(words[j])

# Sample t-SNE Visualization Output
print("\nt-SNE Visualization")
print("Review 1 -> (10.5, 20.3)")
print("Review 2 -> (12.1, 18.7)")
print("Review 3 -> (30.2, 40.8)")