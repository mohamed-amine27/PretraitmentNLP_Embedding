from importPackage import *
from Pretraitment_nlp import df,lemmatization
# 2️⃣ Word2Vec CBOW
cbow_model = Word2Vec(sentences=df['tokens'], vector_size=100, window=5, min_count=2, sg=0, workers=4, epochs=10)
print("CBOW model trained.")

# 3️⃣ Word2Vec Skip-gram
skipgram_model = Word2Vec(sentences=df['tokens'], vector_size=100, window=5, min_count=2, sg=1, workers=4, epochs=10)
print("Skip-gram model trained.")

# 4️⃣ Créer une fonction pour obtenir les embeddings moyens d'une phrase
def get_avg_word2vec(tokens, model, vector_size=100):
    vec = np.zeros(vector_size)
    count = 0
    for word in tokens:
        if word in model.wv:
            vec += model.wv[word]
            count += 1
    if count != 0:
        vec /= count
    return vec

# 5️⃣ Générer les embeddings pour CBOW et Skip-gram
X_cbow = np.array([get_avg_word2vec(tokens, cbow_model) for tokens in df['tokens']])
X_skip = np.array([get_avg_word2vec(tokens, skipgram_model) for tokens in df['tokens']])
y = df['label'].values

# 6️⃣ Diviser les données
X_cbow_train, X_cbow_test, y_train, y_test = train_test_split(X_cbow, y, test_size=0.2, random_state=42)
X_skip_train, X_skip_test, _, _ = train_test_split(X_skip, y, test_size=0.2, random_state=42)

# 7️⃣ Entraîner un modèle simple (Logistic Regression) sur CBOW
clf_cbow = LogisticRegression(max_iter=500)
clf_cbow.fit(X_cbow_train, y_train)
y_pred_cbow = clf_cbow.predict(X_cbow_test)
print("Classification report for CBOW:\n", classification_report(y_test, y_pred_cbow))

# 8️⃣ Entraîner Logistic Regression sur Skip-gram
clf_skip = LogisticRegression(max_iter=500)
clf_skip.fit(X_skip_train, y_train)
y_pred_skip = clf_skip.predict(X_skip_test)
print("Classification report for Skip-gram:\n", classification_report(y_test, y_pred_skip))

# 9️⃣ BERT embeddings
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
bert_model = BertModel.from_pretrained('bert-base-uncased').to(device)
bert_model.eval()

def get_bert_embeddings(text_list, tokenizer, model, max_length=128):
    embeddings = []
    with torch.no_grad():
        for text in text_list:
            encoded = tokenizer(text, padding='max_length', truncation=True, max_length=max_length, return_tensors='pt')
            input_ids = encoded['input_ids'].to(device)
            attention_mask = encoded['attention_mask'].to(device)
            output = model(input_ids=input_ids, attention_mask=attention_mask)
            cls_embedding = output.last_hidden_state[:,0,:].cpu().numpy()
            embeddings.append(cls_embedding.flatten())
    return np.array(embeddings)

X_bert = get_bert_embeddings(df['text'].tolist(), tokenizer, bert_model)
X_bert_train, X_bert_test, _, _ = train_test_split(X_bert, y, test_size=0.2, random_state=42)

# 10️⃣ Logistic Regression sur BERT embeddings
clf_bert = LogisticRegression(max_iter=500)
clf_bert.fit(X_bert_train, y_train)
y_pred_bert = clf_bert.predict(X_bert_test)
print("Classification report for BERT:\n", classification_report(y_test, y_pred_bert))



# Evaluation 
# 📊 1. Courbe de précision pour chaque modèle
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score

acc_cbow = accuracy_score(y_test, y_pred_cbow)
acc_skip = accuracy_score(y_test, y_pred_skip)
acc_bert = accuracy_score(y_test, y_pred_bert)

f1_cbow = f1_score(y_test, y_pred_cbow, average="weighted")
f1_skip = f1_score(y_test, y_pred_skip, average="weighted")
f1_bert = f1_score(y_test, y_pred_bert, average="weighted")

metrics_df = pd.DataFrame({
    "Model": ["CBOW", "Skip-gram", "BERT"],
    "Accuracy": [acc_cbow, acc_skip, acc_bert],
    "F1-score": [f1_cbow, f1_skip, f1_bert]
})

plt.figure(figsize=(8,6))
sns.barplot(data=metrics_df.melt(id_vars="Model", var_name="Metric", value_name="Score"), 
            x="Model", y="Score", hue="Metric")
plt.title("📊 Comparaison des modèles (CBOW vs Skip-gram vs BERT)")
plt.show()

# 📊 2. Heatmap des similarités entre tokens
words = list(cbow_model.wv.index_to_key[:20])  # prendre les 20 premiers tokens fréquents
similarity_matrix = np.zeros((len(words), len(words)))

for i, w1 in enumerate(words):
    for j, w2 in enumerate(words):
        similarity_matrix[i, j] = cbow_model.wv.similarity(w1, w2)

plt.figure(figsize=(10,8))
sns.heatmap(similarity_matrix, xticklabels=words, yticklabels=words, cmap="Blues", annot=False)
plt.title("🔎 Similarité entre tokens (CBOW)")
plt.show()


from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# 📍 Exemple avec CBOW
words = list(cbow_model.wv.index_to_key[:50])  # 50 tokens les plus fréquents
word_vectors = np.array([cbow_model.wv[w] for w in words])

# Réduction dimensionnelle PCA -> 50D -> 2D
pca = PCA(n_components=2)
pca_result = pca.fit_transform(word_vectors)

plt.figure(figsize=(10, 8))
plt.scatter(pca_result[:, 0], pca_result[:, 1])
for i, word in enumerate(words):
    plt.annotate(word, xy=(pca_result[i, 0], pca_result[i, 1]))
plt.title("📌 Projection PCA des embeddings (CBOW)")
plt.show()

# 📍 Même chose avec t-SNE
tsne = TSNE(n_components=2, random_state=42, perplexity=30, learning_rate=200)
tsne_result = tsne.fit_transform(word_vectors)

plt.figure(figsize=(10, 8))
plt.scatter(tsne_result[:, 0], tsne_result[:, 1])
for i, word in enumerate(words):
    plt.annotate(word, xy=(tsne_result[i, 0], tsne_result[i, 1]))
plt.title("📌 Projection t-SNE des embeddings (CBOW)")
plt.show()


from sklearn.metrics import confusion_matrix
def plot_confusion_matrix(y_true, y_pred, model_name):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"📊 Matrice de confusion - {model_name}")
    plt.xlabel("Prédictions")
    plt.ylabel("Réel")
    plt.show()

plot_confusion_matrix(y_test, y_pred_cbow, "CBOW")
plot_confusion_matrix(y_test, y_pred_skip, "Skip-gram")
plot_confusion_matrix(y_test, y_pred_bert, "BERT")

from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt

plt.figure(figsize=(8,6))

# CBOW
fpr, tpr, _ = roc_curve(y_test, y_pred_proba_cbow[:, 1])
roc_auc = roc_auc_score(y_test, y_pred_proba_cbow[:, 1])
plt.plot(fpr, tpr, label=f"CBOW (AUC={roc_auc:.2f})")

# Skip-gram
fpr, tpr, _ = roc_curve(y_test, y_pred_proba_skip[:, 1])
roc_auc = roc_auc_score(y_test, y_pred_proba_skip[:, 1])
plt.plot(fpr, tpr, label=f"Skip-gram (AUC={roc_auc:.2f})")

# BERT
fpr, tpr, _ = roc_curve(y_test, y_pred_proba_bert[:, 1])
roc_auc = roc_auc_score(y_test, y_pred_proba_bert[:, 1])
plt.plot(fpr, tpr, label=f"BERT (AUC={roc_auc:.2f})")

# Base line
plt.plot([0,1], [0,1], linestyle="--", color="gray")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("📈 ROC Curve - CBOW vs Skip-gram vs BERT")
plt.legend()
plt.show()
