import joblib

# Load the model and vectorizer
tfidf = joblib.load('tfidf_vectorizer.pkl')
clf = joblib.load('classifier.pkl')

# Test with a sample spam message
test_text = 'Congratulations! You have won a free iPhone. Click here to claim your prize!'
X = tfidf.transform([test_text])
pred = clf.predict(X)
print(f'Test text: {test_text}')
print(f'Prediction: {pred[0]} (type: {type(pred[0])})')
print(f'Prediction classes: {clf.classes_ if hasattr(clf, "classes_") else "No classes_ attribute"}')

# Test with a ham message
test_text2 = 'Hello, how are you doing today?'
X2 = tfidf.transform([test_text2])
pred2 = clf.predict(X2)
print(f'Test text: {test_text2}')
print(f'Prediction: {pred2[0]} (type: {type(pred2[0])})')
