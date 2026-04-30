

import os
import json
from datetime import datetime
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, jsonify, redirect, url_for, send_file

import plotly
import plotly.express as px
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

app = Flask(__name__)
app.secret_key = 'scholartrack_secret_2026'

DB_PATH = "data_eleves.csv"
USER_DB = {"admin": "admin123", "proviseur": "ecole2026"}

# 20 élèves camerounais pré-enregistrés
DEMO_DATA = [
    ['Fouda Jean', 'Centre', 'M', 14, '3e', 12.5, 5, 8, 2, 3, 'Université'],
    ['Biya Marie', 'Centre', 'F', 13, '4e', 14.0, 2, 12, 1, 3, 'Université'],
    ['Nkono Paul', 'Littoral', 'M', 15, '3e', 9.0, 15, 4, 8, 2, 'Primaire'],
    ['Essomba Lucie', 'Ouest', 'F', 12, '5e', 13.5, 3, 10, 3, 3, 'Secondaire'],
    ['Mballa David', 'Nord', 'M', 16, '2nde', 8.0, 20, 2, 12, 1, 'Aucun'],
    ['Ngono Rose', 'Sud', 'F', 14, '3e', 15.5, 1, 15, 1, 3, 'Université'],
    ['Zambo Ali', 'Extreme-Nord', 'M', 15, '2nde', 7.5, 25, 1, 15, 1, 'Aucun'],
    ['Meka Sylvie', 'Centre', 'F', 13, '4e', 11.0, 8, 6, 4, 2, 'Secondaire'],
    ['Eyango Marc', 'Littoral', 'M', 14, '3e', 10.5, 10, 5, 5, 2, 'Secondaire'],
    ['Toko Amina', 'Nord-Ouest', 'F', 16, '1ere', 16.0, 0, 18, 2, 3, 'Université'],
    ['Bello Issa', 'Sud-Ouest', 'M', 12, '5e', 12.0, 6, 7, 3, 2, 'Primaire'],
    ['Ngo Mba', 'Est', 'F', 15, '2nde', 9.5, 12, 3, 10, 1, 'Primaire'],
    ['Mfomo Pierre', 'Adamaoua', 'M', 13, '4e', 11.5, 7, 8, 6, 2, 'Secondaire'],
    ['Onguene Esther', 'Centre', 'F', 14, '3e', 13.0, 4, 9, 2, 3, 'Université'],
    ['Atangana Serge', 'Littoral', 'M', 17, 'Tle', 14.5, 2, 14, 1, 3, 'Université'],
    ['Ntolo Alice', 'Ouest', 'F', 12, '5e', 10.0, 9, 5, 7, 2, 'Primaire'],
    ['Etoundi Oscar', 'Nord', 'M', 15, '2nde', 8.5, 18, 2, 14, 1, 'Aucun'],
    ['Mbarga Julie', 'Sud', 'F', 13, '4e', 12.5, 5, 7, 3, 2, 'Secondaire'],
    ['Ebah Michel', 'Extreme-Nord', 'M', 16, '1ere', 10.5, 11, 6, 8, 2, 'Secondaire'],
    ['Mvondo Yvette', 'Centre', 'F', 17, 'Tle', 15.0, 1, 16, 1, 3, 'Université']
]

COLS = ['nom', 'region', 'sexe', 'age', 'classe', 'moyenne', 'absent', 'etude', 'distance', 'repas', 'parents']

def init_db():
    if not os.path.exists(DB_PATH):
        df = pd.DataFrame(DEMO_DATA, columns=COLS)
        df['id'] = range(1, len(df) + 1)
        df['date_creation'] = datetime.now().strftime('%Y-%m-%d %H:%M')
        df['reussite'] = df['moyenne'].apply(lambda x: 'Admis' if x >= 10 else 'Échec')
        df.to_csv(DB_PATH, index=False)
        print(f"✅ {len(df)} élèves pré-enregistrés")
        return df
    return pd.read_csv(DB_PATH)

# ============================================================================
# ROUTES PRINCIPALES
# ============================================================================

@app.route('/')
def index():
    df = pd.read_csv(DB_PATH) if os.path.exists(DB_PATH) else init_db()
    admis = len(df[df['moyenne'] >= 10])
    echec = len(df[df['moyenne'] < 10])
    classes = df['classe'].value_counts().to_dict()
    return render_template('index.html', nb=len(df), admis=admis, echec=echec, 
                         classes=classes, date=datetime.now().strftime('%d/%m/%Y'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        if username in USER_DB and USER_DB[username] == password:
            return redirect('/collecte')
        return render_template('login.html', error="Identifiants incorrects")
    return render_template('login.html', error=None)

@app.route('/collecte')
def collecte():
    return render_template('collecte.html')

@app.route('/save', methods=['POST'])
def save():
    try:
        d = {c: request.form[c] for c in ['nom', 'region', 'sexe', 'classe', 'parents']}
        for c in ['age', 'absent', 'etude', 'repas']:
            d[c] = int(request.form[c])
        for c in ['moyenne', 'distance']:
            d[c] = float(request.form[c])
        d['reussite'] = 'Admis' if d['moyenne'] >= 10 else 'Échec'
        d['id'] = int(datetime.now().timestamp())
        d['date_creation'] = datetime.now().strftime('%Y-%m-%d %H:%M')
        
        df = pd.read_csv(DB_PATH) if os.path.exists(DB_PATH) else init_db()
        df = pd.concat([df, pd.DataFrame([d])], ignore_index=True)
        df.to_csv(DB_PATH, index=False)
        
        return jsonify({"status": "success", "moyenne": d['moyenne'], "reussite": d['reussite']})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

@app.route('/liste')
def liste():
    df = pd.read_csv(DB_PATH) if os.path.exists(DB_PATH) else init_db()
    df_display = df[['id', 'nom', 'classe', 'moyenne', 'reussite', 'absent']].copy()
    return render_template('liste.html', 
                         table=df_display.to_html(classes='table', index=False),
                         nb=len(df))

@app.route('/supprimer/<int:id>')
def supprimer(id):
    df = pd.read_csv(DB_PATH) if os.path.exists(DB_PATH) else init_db()
    df = df[df['id'] != id]
    df.to_csv(DB_PATH, index=False)
    return redirect('/liste')

@app.route('/recherche', methods=['GET', 'POST'])
def recherche():
    resultats = None
    if request.method == 'POST':
        nom = request.form.get('nom', '').lower()
        df = pd.read_csv(DB_PATH) if os.path.exists(DB_PATH) else init_db()
        resultats = df[df['nom'].str.lower().str.contains(nom)]
        resultats = resultats.to_dict('records') if len(resultats) > 0 else []
    return render_template('recherche.html', resultats=resultats)

@app.route('/export')
def export():
    df = pd.read_csv(DB_PATH) if os.path.exists(DB_PATH) else init_db()
    filename = f"eleves_{datetime.now().strftime('%Y%m%d')}.csv"
    df.to_csv(filename, index=False)
    return send_file(filename, as_attachment=True)

# ============================================================================
# ANALYSES EC2
# ============================================================================

@app.route('/analyses')
def analyses():
    df = pd.read_csv(DB_PATH) if os.path.exists(DB_PATH) else init_db()
    graphs = {}
    
    # 1. Régression linéaire simple
    fig1 = px.scatter(df, x='etude', y='moyenne', trendline='ols', color='reussite',
                     title='1. RÉGRESSION LINÉAIRE SIMPLE : Heures d\'étude vs Moyenne',
                     labels={'etude': 'Heures d\'étude/semaine', 'moyenne': 'Moyenne (/20)'},
                     color_discrete_map={'Admis': '#2ecc71', 'Échec': '#e74c3c'})
    graphs['g1'] = json.dumps(fig1, cls=plotly.utils.PlotlyJSONEncoder)
    
    # 2. Régression linéaire multiple (3D)
    Xm = df[['age', 'etude', 'absent']].values
    ym = df['moyenne'].values
    LinearRegression().fit(Xm, ym)
    
    fig2 = px.scatter_3d(df, x='age', y='etude', z='moyenne', color='reussite',
                        title='2. RÉGRESSION LINÉAIRE MULTIPLE : Âge + Étude + Absences → Moyenne',
                        labels={'age': 'Âge', 'etude': 'Heures étude', 'moyenne': 'Moyenne'},
                        color_discrete_map={'Admis': '#2ecc71', 'Échec': '#e74c3c'})
    graphs['g2'] = json.dumps(fig2, cls=plotly.utils.PlotlyJSONEncoder)
    
    # 3. ACP - Réduction de dimension
    X = df[['age', 'moyenne', 'absent', 'etude', 'distance', 'repas']].dropna()
    sc = StandardScaler().fit_transform(X)
    pc = PCA(n_components=2).fit_transform(sc)
    p = pd.DataFrame(pc, columns=['PC1', 'PC2'])
    p['reussite'] = df.loc[X.index, 'reussite'].values
    
    fig3 = px.scatter(p, x='PC1', y='PC2', color='reussite',
                     title='3. ACP - RÉDUCTION DE DIMENSIONNALITÉ',
                     color_discrete_map={'Admis': '#2ecc71', 'Échec': '#e74c3c'})
    graphs['g3'] = json.dumps(fig3, cls=plotly.utils.PlotlyJSONEncoder)
    
    # 4. Classification supervisée (KNN)
    Xknn = df[['etude', 'absent']].values
    yknn = df['reussite'].values
    KNeighborsClassifier(n_neighbors=3).fit(Xknn, yknn)
    
    fig4 = px.scatter(df, x='etude', y='absent', color='reussite',
                     title='4. CLASSIFICATION SUPERVISÉE (KNN) : Prédiction Réussite/Échec',
                     labels={'etude': 'Heures d\'étude', 'absent': 'Jours d\'absence'},
                     color_discrete_map={'Admis': '#2ecc71', 'Échec': '#e74c3c'},
                     size='age', hover_data=['nom', 'moyenne'])
    graphs['g4'] = json.dumps(fig4, cls=plotly.utils.PlotlyJSONEncoder)
    
    # 5. Classification non-supervisée (K-Means)
    Xkm = df[['etude', 'moyenne']].copy()
    km = KMeans(n_clusters=3, random_state=42, n_init=10)
    Xkm['Cluster'] = [f'Groupe {c+1}' for c in km.fit_predict(Xkm)]
    
    fig5 = px.scatter(Xkm, x='etude', y='moyenne', color='Cluster',
                     title='5. CLASSIFICATION NON-SUPERVISÉE (K-Means) : 3 Profils d\'élèves',
                     color_discrete_sequence=px.colors.qualitative.Set1)
    graphs['g5'] = json.dumps(fig5, cls=plotly.utils.PlotlyJSONEncoder)
    
    # 6. Matrice de corrélation
    corr = df[['age', 'moyenne', 'absent', 'etude', 'distance', 'repas']].corr()
    fig6 = px.imshow(corr, text_auto='.2f', title='6. MATRICE DE CORRÉLATION',
                    color_continuous_scale='RdBu_r', zmin=-1, zmax=1)
    graphs['g6'] = json.dumps(fig6, cls=plotly.utils.PlotlyJSONEncoder)
    
    # 7. Distribution par classe
    fig7 = px.box(df, x='classe', y='moyenne', color='classe',
                 title='7. DISTRIBUTION DES MOYENNES PAR CLASSE')
    graphs['g7'] = json.dumps(fig7, cls=plotly.utils.PlotlyJSONEncoder)
    
    # 8. Éducation des parents
    dp = df.groupby('parents')['moyenne'].mean().reset_index()
    fig8 = px.bar(dp, x='parents', y='moyenne', color='parents',
                 title='8. MOYENNE SELON L\'ÉDUCATION DES PARENTS')
    graphs['g8'] = json.dumps(fig8, cls=plotly.utils.PlotlyJSONEncoder)
    
    stats = {
        'nb': len(df),
        'moy': round(df['moyenne'].mean(), 2),
        'reus': round((df['moyenne'] >= 10).mean() * 100, 1),
        'abs': round(df['absent'].mean(), 1),
        'etu': round(df['etude'].mean(), 1),
        'dist': round(df['distance'].mean(), 1)
    }
    
    return render_template('analyses.html', graphs=graphs, stats=stats)

# ============================================================================
# LANCEMENT
# ============================================================================

if __name__ == '__main__':
    init_db()
    print("=" * 60)
    print("🏫 SCHOLARTRACK - Registre des Élèves")
    print("=" * 60)
    print("🌐 http://127.0.0.1:5000")
    print("🔑 http://127.0.0.1:5000/login (admin/admin123)")
    print("📊 http://127.0.0.1:5000/analyses")
    print("📋 http://127.0.0.1:5000/liste")
    print("🔍 http://127.0.0.1:5000/recherche")
    print("=" * 60)
    app.run(debug=True, host='0.0.0.0', port=5000)
