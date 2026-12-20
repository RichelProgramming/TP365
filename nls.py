import pandas as pd
# pour créer des colonnes car notre dataset n'a pas de colonnes
colonnes = [ "duration", "protocol_type","service","flag","src_bytes","dst_bytes","land","wrong_fragment","urgent","hot",
             "num_failed_logins","logged_in","num_compromised","root_shell","su_attempted","num_root","num_file_creations","num_shells","num_access_files","num_outbound_cmds",
             "is_host_login","is_guest_login","count","srv_count","serror_rate","srv_serror_rate","rerror_rate","srv_rerror_rate","same_srv_rate","diff_srv_rate","srv_diff_host_rate",
             "dst_host_count","dst_host_srv_count","dst_host_same_srv_rate","dst_host_diff_srv_rate","dst_host_same_src_port_rate","dst_host_srv_diff_host_rate","dst_host_serror_rate",
             "dst_host_srv_serror_rate","dst_host_rerror_rate","dst_host_srv_rerror_rate","label","difficulty"]

# 1. chargement de la dataset d'entrainement

chemin = r"C:\Users\Marc Clovys\Downloads\KDDTrain+.txt"
df = pd.read_csv(chemin, header=None, names=colonnes)
print("Taille au départ :", df.shape)


# 2. nettoyage des données
    #gérons le cas des valeurs manquantes : on les compte, puis on supprime les lignes concernées
print("Valeurs manquantes :", df.isnull().sum())
df = df.dropna()

    #cas des doublons : on les compte , puis on garde une seule copie de chaque ligne
print("Doublons :", df.duplicated().sum())
df = df.drop_duplicates()

print("Tailles après le nettoyage :", df.shape)


#3. création de la cible
    # 0 pour connexion normale , 1 attaque

df["attaque"] = (df["label"] != "normal").astype(int)

    #on supprime label (car il donnerait la reponse aux modèles)
    #et difficulty ( inutile pour notre IDS)
df = df.drop(columns=["label","difficulty"])
print(df["attaque"].value_counts())



#4. encodage
    #les modèles ne comprennent que les nombres
    #get_dummies transforme chaque colonne texte en colonnes de 0 et de 1

df = pd.get_dummies(df, columns=["protocol_type","service","flag"])
print("Taille finale:", df.shape)


#5. chargement de la dataset de test

chemin_test = r"C:\Users\Marc Clovys\Downloads\KDDTest+.txt"
df_test = pd.read_csv(chemin_test, header=None, names=colonnes)
df_test["attaque"] = (df_test["label"] != "normal").astype(int)
df_test = df_test.drop(columns=["label","difficulty"])
df_test = pd.get_dummies(df_test, columns=["protocol_type","service","flag"])

    #le test doit avoir exactement les mêmes colonnes que l'entrainement

df_test = df_test.reindex(columns=df.columns, fill_value=0)

#6. séparations des entrées (X) et la réponse (y)

X_train = df.drop(columns=["attaque"])
y_train = df["attaque"]
X_test = df_test.drop(columns=["attaque"])
y_test = df_test["attaque"]

#7. entraînement de RANDOM FOREST

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

modele = RandomForestClassifier(n_estimators=100,random_state=42 , n_jobs=-1)
modele.fit(X_train, y_train)

#8. test

y_pred = modele.predict(X_test)
print("precision RANDOM FOREST :", accuracy_score(y_test,y_pred))
print(classification_report(y_test, y_pred))

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier


#9. Normalisation (calcul sur l'entraînement)

scaler = StandardScaler()
X_train_norm = scaler.fit_transform(X_train)
X_test_norm = scaler.transform(X_test)


#10.  Regression Lineaire entrainement et test

lr = LogisticRegression(max_iter=1000)
lr.fit(X_train_norm, y_train)
y_pred_lr = lr.predict(X_test_norm)
print("precision REGRESSION LOGISTIQUE :", accuracy_score(y_test, y_pred_lr))
print (classification_report(y_test, y_pred_lr))

#11.  Arbre de Decision entrainement et test

arbre = DecisionTreeClassifier(random_state=42)
arbre.fit(X_train, y_train)
y_pred_arbre = arbre.predict(X_test)
print("precision ARBRE DE DECISION :", accuracy_score(y_test, y_pred_arbre))
print(classification_report(y_test, y_pred_arbre))

#12. tableau comparatif entre les modèles

from sklearn.metrics import recall_score

resultats = pd.DataFrame({"Modèle":["RANDOM FOREST","REGRESSION LOGISTIQUE","ARBRE DE DECISION"],
                          "Précision globale" :[accuracy_score(y_test,y_pred),
                                               accuracy_score(y_test,y_pred_lr),
                                               accuracy_score(y_test,y_pred_arbre)],
                          "Rappel attaque" :[
                              recall_score(y_test,y_pred),
                              recall_score(y_test,y_pred_lr),
                              recall_score(y_test,y_pred_arbre)],})
print(resultats.round(3))



