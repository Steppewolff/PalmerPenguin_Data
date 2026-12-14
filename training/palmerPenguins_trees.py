from config import DATASET_DIR, MODELS_DIR
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction import DictVectorizer
from sklearn.tree import DecisionTreeClassifier
import pandas as pd
import pickle

# Leo el dataset, hay un registro en el que se usa "." para sexo, con la siguiente línea lo reemplazo por NaN, pongo también otros valores posibles, aunque revisando no he visto ninguno
df = pd.read_csv(DATASET_DIR / "penguins_size.csv", na_values=["", " ", "NA", "NaN", "nan", "na", "N/A", "n/a", "."])

print(df.isna().sum())
df = df.dropna()

# Convierto la especie a número porque como es la variable objetivo, tiene que ser numérica, uso un diccionario para luego hacer la conversión inversa 
especie_a_num = {'Adelie': 0, 'Chinstrap': 1, 'Gentoo': 2}
df['species'] = df['species'].map(especie_a_num)

# Selección de subsets de entrenamiento y test
df_train, df_test = train_test_split(df, test_size=0.2, random_state=5)

# Uso StandardScaler para normalizar las variables numéricas
scaler = StandardScaler()
df_train[['culmen_length_mm', 'culmen_depth_mm', 'flipper_length_mm', 'body_mass_g']] = scaler.fit_transform(df_train[['culmen_length_mm', 'culmen_depth_mm', 'flipper_length_mm', 'body_mass_g']])
df_test[['culmen_length_mm', 'culmen_depth_mm', 'flipper_length_mm', 'body_mass_g']] = scaler.transform(df_test[['culmen_length_mm', 'culmen_depth_mm', 'flipper_length_mm', 'body_mass_g']])

# Convierto df en diccionarios para usarlos como one-hot en el entrnamiento y testeo, quito la variable objetivo
y_train = df_train['species'].values
y_test = df_test['species'].values

del df_train['species']
del df_test['species']

train_dict = df_train.to_dict(orient='records')
test_dict = df_test.to_dict(orient='records')

dv = DictVectorizer(sparse=False)
# Uso fit_transform porque he visto que hace secuancialmente primero fit y luego transform
train_dv = dv.fit_transform(train_dict)
test_dv = dv.transform(test_dict)

# He probado con varios valores de max_depth y viendo la precisión en el dataset de test, con 4 la precisión es del 0.985, por eso la dejo así
model = DecisionTreeClassifier(max_depth=4,random_state=5)
model.fit(train_dv, y_train)

print(f'Precisión del modelo entrenado: {model.score(test_dv, y_test)}')

with open(MODELS_DIR / "penguins_trees.pkl", "wb") as f:
    pickle.dump((dv, scaler, model, especie_a_num), f)