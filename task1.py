from nltk.tokenize import sent_tokenize, word_tokenize, WordPunctTokenizer



text = "sometext, for example. And one more sentence for test 123'321."


sentences = sent_tokenize(text)
words = word_tokenize(text)
word_punct = WordPunctTokenizer()
punct_tokens = word_punct.tokenize(text)


print("Токенизация предложений:")
print(sentences)

print("\nТокенизация слов:")
print(words)

print("\nТокенизация пунктуации:")
print(punct_tokens)