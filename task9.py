from nltk.tokenize import RegexpTokenizer, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem.snowball import SnowballStemmer
from gensim import models, corpora

with open('lab02_data.txt', 'r', encoding='utf-8') as file:
    text = file.read()

tokenizer = RegexpTokenizer(r'\w+')
stop_words = set(stopwords.words('english'))
stemmer = SnowballStemmer('english')

sentences = sent_tokenize(text)

tokens = []

for sentence in sentences:
    words = tokenizer.tokenize(sentence.lower())

    words = [word for word in words if word not in stop_words]

    words = [stemmer.stem(word) for word in words]

    if words:
        tokens.append(words)

dict_tokens = corpora.Dictionary(tokens)

doc_term_mat = [
    dict_tokens.doc2bow(token)
    for token in tokens
]
num_topics = 2

ldamodel = models.ldamodel.LdaModel(
    doc_term_mat,
    num_topics=num_topics,
    id2word=dict_tokens,
    passes=25,
    random_state=42
)

for topic_id in range(num_topics):
    print(f"\nТема {topic_id + 1}:")

    words = ldamodel.show_topic(topic_id, topn=5)

    for word, weight in words:
        print(f"{word}: {weight:.4f}")