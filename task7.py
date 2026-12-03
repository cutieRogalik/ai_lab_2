import random

from nltk import NaiveBayesClassifier
from nltk.classify import accuracy as nltk_accuracy
from nltk.corpus import names


def extract_features(name, N):
    return {'suffix': name[-N:].lower()}

male_list = [(name, 'male') for name in names.words('male.txt')]
female_list = [(name, 'female') for name in names.words('female.txt')]

data = male_list + female_list

random.seed(42)
random.shuffle(data)


test_names = [
    "Amelia",
    "Sam",
    "Mark",
    "John",
    "Daniel",
    "Alex",
    "Victoria",
    "Max"
]

for N in range(1, 6):
    print(f"\n========== N = {N} ==========")

    featuresets = [
        (extract_features(name, N), gender)
        for name, gender in data
    ]

    train_size = int(len(featuresets) * 0.8)

    train_set = featuresets[:train_size]
    test_set = featuresets[train_size:]

    classifier = NaiveBayesClassifier.train(train_set)

    acc = nltk_accuracy(classifier, test_set)

    print(f"Точность классификатора: {acc * 100:.2f}%")
    print("\nРезультаты прогнозирования:")

    for name in test_names:
        features = extract_features(name, N)
        prediction = classifier.classify(features)

        print(f"{name}: {prediction}")