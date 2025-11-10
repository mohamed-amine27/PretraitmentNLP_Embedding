from importPackage import *
df=pd.read_csv(r"C:\Users\moham\OneDrive\Documents\Fake or Real News Dataset\train.csv")
df[['text','label']]=df['text;label'].str.split(";",expand=True)
df['label']=df['label'].astype(int)
df=df.drop(columns=["text;label"])
# Remove special characters
def removing_special_characters(text):
    formatted_text=re.sub("[^a-zA-Z0-9:$-,%.]+",' ',text)
    return formatted_text
df['text']=df['text'].apply(removing_special_characters)
# lower casing text
def lower_casing_text(text):
    text=text.lower()
    return text
df['text']=df['text'].apply(lower_casing_text)
# removing stopwords
stopwords_english=stopwords.words('english')
def removing_stopwords(text):
    tokens=word_tokenize(text)
    filtered_stopwords_punctuation=[word for word in tokens if word not in stopwords_english and  word not in string.punctuation]
    
    return filtered_stopwords_punctuation
df['tokens']=df['text'].apply(lambda x:removing_stopwords(x))
# Lemmatization
def get_wordnet_pos(tag):
    if tag.startswith('J'):
        return wordnet.ADJ
    elif tag.startswith('V'):
        return wordnet.VERB
    if tag.startswith('N'):
        return wordnet.NOUN
    if tag.startswith('R'):
        return wordnet.ADV
    else:
       return wordnet.NOUN
def lemmatization(tokens):
   
    pos_tags = nltk.pos_tag(tokens)
    lemma = [lemmatizer.lemmatize(word, get_wordnet_pos(tag)) for word, tag in pos_tags]
    
    return lemma
df['tokens'] = df['tokens'].apply(lemmatization)
      
         