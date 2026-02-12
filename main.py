import nltk
import stanza
import string

# Download required NLTK resources (run once)
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

stanza.download('en')

from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Initialize tools
nlp = stanza.Pipeline(lang='en', processors='tokenize,pos,lemma,depparse')
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# Input text
text = (
    "My name is Dang Ngoc Chau. "
    "I'm 20 years old. "
    "My email is 23DH715588@st.huflit.edu.vn. "
    "I am fond of the course Computational Linguistics."
)

print("ORIGINAL TEXT:\n", text)
print("-" * 60)

# Sentence segmentation
sentences = sent_tokenize(text)
print("NLTK SENTENCE SEGMENTATION:")
for i, sentence in enumerate(sentences, 1):
    print(f"Sentence {i}: {sentence}")
print("-" * 60)

# Word tokenization
words = word_tokenize(text)
print("NLTK WORD TOKENIZATION:")
print(words)
print("-" * 60)

# Normalization
lower_words = [w.lower() for w in words]
no_punct = [w for w in lower_words if w not in string.punctuation]
no_stopwords = [w for w in no_punct if w not in stop_words]
lemmatized_words = [lemmatizer.lemmatize(w) for w in no_stopwords]

print("NORMALIZED WORDS:")
print(lemmatized_words)
print("-" * 60)

normalized_text = " ".join(lemmatized_words)
print("NORMALIZED TEXT:\n", normalized_text)
print("-" * 60)

# Stanza processing
doc = nlp(normalized_text)

# POS tagging
print("STANZA POS TAGGING:")
for sent in doc.sentences:
    for word in sent.words:
        print(f"{word.text}\t{word.upos}")
print("-" * 60)

# Dependency parsing
print("STANZA DEPENDENCY PARSING:")
for sent in doc.sentences:
    for word in sent.words:
        head_word = sent.words[word.head - 1].text if word.head != 0 else "ROOT"
        print(f"Word: {word.text}\tHead: {head_word}\tRelation: {word.deprel}")
print("-" * 60)

# Constituency parsing note
print("CONSTITUENCY PARSING:")
print("Stanza does not support constituency parsing directly.")
print("-" * 60)
