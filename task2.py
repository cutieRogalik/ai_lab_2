from nltk.stem.porter import PorterStemmer;
from nltk.stem.lancaster import LancasterStemmer;
from nltk.stem.snowball import SnowballStemmer;

words = [
    "book",
    "booking",
    "sell",
    "seller",
    "selling",
    "connected",
    "connecting",
    "connection",
    "some",
    "something",
    "someone",
    "somebody"
]

porter = PorterStemmer()
lancaster = LancasterStemmer()
snowball = SnowballStemmer("english")


print(f"{'Слово':<15} {'Porter':<15} {'Lancaster':<15} {'Snowball':<15}")
print("-" * 60)

for word in words:
    porter_word = porter.stem(word)
    lancaster_word = lancaster.stem(word)
    snowball_word = snowball.stem(word)

    print(f"{word:<15} {porter_word:<15} {lancaster_word:<15} {snowball_word:<15}")