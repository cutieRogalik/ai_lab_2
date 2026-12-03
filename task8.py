import nltk
import random

from nltk.corpus import movie_reviews
from nltk.classify import NaiveBayesClassifier
from nltk.classify.util import accuracy as nltk_accuracy


def extract_features(words):
    return {word.lower(): True for word in words}


fileids_pos = movie_reviews.fileids('pos')
fileids_neg = movie_reviews.fileids('neg')

features_pos = [
    (extract_features(movie_reviews.words(fileids=[f])), 'Positive')
    for f in fileids_pos
]

features_neg = [
    (extract_features(movie_reviews.words(fileids=[f])), 'Negative')
    for f in fileids_neg
]

random.seed(42)
random.shuffle(features_pos)
random.shuffle(features_neg)

num_pos = int(len(features_pos) * 0.8)
num_neg = int(len(features_neg) * 0.8)

features_train = features_pos[:num_pos] + features_neg[:num_neg]
features_test = features_pos[num_pos:] + features_neg[num_neg:]

random.shuffle(features_train)
random.shuffle(features_test)

classifier = NaiveBayesClassifier.train(features_train)

acc = nltk_accuracy(classifier, features_test)

print(f"Точность классификатора: {acc * 100:.2f}%")

classifier.show_most_informative_features(20)

test_reviews = [
    "This movie was amazing and I really enjoyed it.",
    "The film was boring and the story was terrible.",
    "The actors played very well and the movie was great.",
    "I did not like this film because it was too slow.",
    "The movie had a good story and beautiful scenes."
]


for review in test_reviews:
    words = nltk.word_tokenize(review)
    features = extract_features(words)

    probabilities = classifier.prob_classify(features)

    positive_prob = probabilities.prob('Positive')
    negative_prob = probabilities.prob('Negative')

    sentiment = probabilities.max()

    print("\nОтзыв:", review)
    print(f"Positive: {positive_prob * 100:.2f}%")
    print(f"Negative: {negative_prob * 100:.2f}%")
    print("Тональность:", sentiment)