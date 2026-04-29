import os, json
from datetime import datetime
import pandas as pd, numpy as np
from flask import Flask, render_template, request, jsonify
import plotly, plotly.express as px
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

app = Flask(__name__)

D = [
    ['Fouda Jean','Centre','M',14,'3e',12.5,5,8,2,3,'Université'],
    ['Biya Marie','Centre','F',13,'4e',14.0,2,12,1,3,'Université'],
    ['Nkono Paul','Littoral','M',15,'3e',9.0,15,4,8,2,'Primaire'],
    ['Essomba Lucie','Ouest','F',12,'5e',13.5,3,10,3,3,'Secondaire'],
    ['Mballa David','Nord','M',16,'2nde',8.0,20,2,12,1,'Aucun'],
    ['Ngono Rose','Sud','F',14,'3e',15.5,1,15,1,3,'Université'],
    ['Zambo Ali','Extreme-Nord','M',15,'2nde',7.5,25,1,15,1,'Aucun'],
    ['Meka Sylvie','Centre','F',13,'4e',11.0,8,6,4,2,'Secondaire'],
    ['Eyango Marc','Littoral','M',14,'3e',10.5,10,5,5,2,'Secondaire'],
    ['Toko Amina','Nord-Ouest','F',16,'1ere',16.0,0,18,2,3,'Université'],
    ['Bello Issa','Sud-Ouest','M',12,'5e',12.0,6,7,3,2,'Primaire'],
    ['Ngo Mba','Est','F',15,'2nde',9.5,12,3,10,1,'Primaire'],
    ['Mfomo Pierre','Adamaoua','M',13,'4e',11.5,7,8,6,2,'Secondaire'],
    ['Onguene Esther','Centre','F',14,'3e',13.0,4,9,2,3,'Université'],
    ['Atangana Serge','Littoral','M',17,'Tle',14.5,2,14,1,3,'Université'],
    ['Ntolo Alice','Ouest','F',12,'5e',10.0,9,5,7,2,'Primaire'],
    ['Etoundi Oscar','Nord','M',15,'2nde',8.5,18,2,14,1,'Aucun'],
    ['Mbarga Julie','Sud','F',13,'4e',12.5,5,7,3,2,'Secondaire'],
    ['Ebah Michel','Extreme-Nord','M',16,'1ere',10.5,11,6,8,2,'Secondaire'],
    ['Mvondo Yvette','Centre','F',17,'Tle',15.0,1,16,1,3,'Université']
]

cols = ['nom','region','sexe','age','classe','moyenne','absent','etude','distance','repas','parents']

def init():
    if not os.path.exists('data.csv'):
        df = pd.DataFrame(D, columns=cols)
        df['id'] = range(1, len(df)+1)
        df['reussite'] = df['moyenne'].apply(lambda x: 'Admis' if x>=10 else 'Échec')
        df.to_csv('data.csv', index=False)
        print("✅ 20 élèves pré-enregistrés")
        return df
    return pd.read_csv('data.csv')

@app.route('/')
def index():
    df = pd.read_csv('data.csv') if os.path.exists('data.csv') else init()
    return render_template('index.html', nb=len(df), a=len(df[df['moyenne']>=10]), e=len(df[df['moyenne']<10]))

@app.route('/collecte')
def collecte():
    return render_template('collecte.html')

@app.route('/save', methods=['POST'])
def save():
    d = {c: request.form[c] for c in ['nom','region','sexe','classe','parents']}
    for c in ['age','absent','etude','repas']: d[c] = int(request.form[c])
    for c in ['moyenne','distance']: d[c] = float(request.form[c])
    d['reussite'] = 'Admis' if d['moyenne']>=10 else 'Échec'
    d['id'] = int(datetime.now().timestamp())
    df = pd.read_csv('data.csv')
    df = pd.concat([df, pd.DataFrame([d])], ignore_index=True)
    df.to_csv('data.csv', index=False)
    return jsonify({"s":"success","m":d['moyenne'],"r":d['reussite']})

@app.route('/analyses')
def analyses():
    df = pd.read_csv('data.csv') if os.path.exists('data.csv') else init()
    g = {}
    
    # ============================================================
    # 1. RÉGRESSION LINÉAIRE SIMPLE : Étude vs Moyenne
    # ============================================================
    f1 = px.scatter(df, x='etude', y='moyenne', trendline='ols', color='reussite',
                    title='1. RÉGRESSION LINÉAIRE SIMPLE : Heures d\'étude vs Moyenne',
                    labels={'etude':'Heures d\'étude/semaine', 'moyenne':'Moyenne (/20)'},
                    color_discrete_map={'Admis':'#2ecc71','Échec':'#e74c3c'})
    g['g1'] = json.dumps(f1, cls=plotly.utils.PlotlyJSONEncoder)
    
    # ============================================================
    # 2. RÉGRESSION LINÉAIRE MULTIPLE : Âge + Étude + Absences → Moyenne
    # ============================================================
    Xm = df[['age','etude','absent']].values
    ym = df['moyenne'].values
    model = LinearRegression().fit(Xm, ym)
    df['moyenne_predite'] = model.predict(Xm).round(2)
    
    f2 = px.scatter_3d(df, x='age', y='etude', z='moyenne', color='reussite',
                       title='2. RÉGRESSION LINÉAIRE MULTIPLE : Âge + Étude + Absences → Moyenne',
                       labels={'age':'Âge', 'etude':'Heures étude', 'moyenne':'Moyenne'},
                       color_discrete_map={'Admis':'#2ecc71','Échec':'#e74c3c'})
    g['g2'] = json.dumps(f2, cls=plotly.utils.PlotlyJSONEncoder)
    
    # ============================================================
    # 3. ACP - RÉDUCTION DE DIMENSIONNALITÉ
    # ============================================================
    X = df[['age','moyenne','absent','etude','distance','repas']].dropna()
    sc = StandardScaler().fit_transform(X)
    pc = PCA(n_components=2).fit_transform(sc)
    p = pd.DataFrame(pc, columns=['PC1','PC2'])
    p['reussite'] = df.loc[X.index, 'reussite'].values
    var_exp = PCA(n_components=2).fit(sc).explained_variance_ratio_.sum()*100
    
    f3 = px.scatter(p, x='PC1', y='PC2', color='reussite',
                    title=f'3. ACP - RÉDUCTION DE DIMENSION (Variance expliquée: {var_exp:.1f}%)',
                    labels={'PC1':'Composante Principale 1', 'PC2':'Composante Principale 2'},
                    color_discrete_map={'Admis':'#2ecc71','Échec':'#e74c3c'})
    g['g3'] = json.dumps(f3, cls=plotly.utils.PlotlyJSONEncoder)
    
    # ============================================================
    # 4. CLASSIFICATION SUPERVISÉE (KNN) : Prédiction Réussite/Échec
    # ============================================================
    Xknn = df[['etude','absent','age']].values
    yknn = df['reussite'].values
    knn = KNeighborsClassifier(n_neighbors=3).fit(Xknn, yknn)
    
    # Créer une grille pour visualiser la frontière de décision
    x_min, x_max = df['etude'].min()-1, df['etude'].max()+1
    y_min, y_max = df['absent'].min()-1, df['absent'].max()+1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100), np.linspace(y_min, y_max, 100))
    Z = knn.predict(np.c_[xx.ravel(), yy.ravel(), np.ones(xx.ravel().shape)*df['age'].mean()])
    Z = np.where(Z=='Admis', 1, 0).reshape(xx.shape)
    
    f4 = px.scatter(df, x='etude', y='absent', color='reussite',
                    title='4. CLASSIFICATION SUPERVISÉE (KNN) : Prédiction Réussite/Échec',
                    labels={'etude':'Heures d\'étude', 'absent':'Absences'},
                    color_discrete_map={'Admis':'#2ecc71','Échec':'#e74c3c'},
                    size='age', hover_data=['nom','moyenne'])
    g['g4'] = json.dumps(f4, cls=plotly.utils.PlotlyJSONEncoder)
    
    # ============================================================
    # 5. CLASSIFICATION NON-SUPERVISÉE (K-Means) : Profils d'élèves
    # ============================================================
    Xkm = df[['etude','moyenne']].copy()
    km = KMeans(n_clusters=3, random_state=42, n_init=10)
    Xkm['Cluster'] = [f'Groupe {c+1} ({["Faible","Moyen","Fort"][c]})' for c in km.fit_predict(Xkm)]
    
    f5 = px.scatter(Xkm, x='etude', y='moyenne', color='Cluster',
                    title='5. CLASSIFICATION NON-SUPERVISÉE (K-Means) : 3 Profils d\'élèves',
                    labels={'etude':'Heures d\'étude/semaine', 'moyenne':'Moyenne (/20)'},
                    color_discrete_sequence=px.colors.qualitative.Set1)
    g['g5'] = json.dumps(f5, cls=plotly.utils.PlotlyJSONEncoder)
    
    # ============================================================
    # 6. ANALYSE COMPLÉMENTAIRE : Matrice de Corrélation
    # ============================================================
    corr = df[['age','moyenne','absent','etude','distance','repas']].corr()
    f6 = px.imshow(corr, text_auto='.2f', title='6. MATRICE DE CORRÉLATION',
                   color_continuous_scale='RdBu_r', zmin=-1, zmax=1)
    g['g6'] = json.dumps(f6, cls=plotly.utils.PlotlyJSONEncoder)
    
    # ============================================================
    # 7. ANALYSE COMPLÉMENTAIRE : Boxplot par Région
    # ============================================================
    f7 = px.box(df, x='region', y='moyenne', color='region',
                title='7. DISTRIBUTION DES MOYENNES PAR RÉGION')
    g['g7'] = json.dumps(f7, cls=plotly.utils.PlotlyJSONEncoder)
    
    # ============================================================
    # 8. ANALYSE COMPLÉMENTAIRE : Éducation des parents
    # ============================================================
    dp = df.groupby('parents')['moyenne'].mean().reset_index()
    f8 = px.bar(dp, x='parents', y='moyenne', color='parents',
                title='8. MOYENNE SELON L\'ÉDUCATION DES PARENTS')
    g['g8'] = json.dumps(f8, cls=plotly.utils.PlotlyJSONEncoder)
    
    s = {'nb':len(df), 'moy':round(df['moyenne'].mean(),2), 
         'reus':round((df['moyenne']>=10).mean()*100,1),
         'abs':round(df['absent'].mean(),1), 'etu':round(df['etude'].mean(),1)}
    
    return render_template('analyses.html', graphs=g, stats=s)

if __name__ == '__main__':
    init()
    print("="*50)
    print("🏫 SCHOLARTRACK")
    print("="*50)
    print("1. Régression linéaire simple")
    print("2. Régression linéaire multiple")
    print("3. ACP - Réduction de dimension")
    print("4. KNN - Classification supervisée")
    print("5. K-Means - Classification non-supervisée")
    print("="*50)
    app.run(debug=True, host='0.0.0.0', port=5000)
