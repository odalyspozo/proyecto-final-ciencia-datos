import pandas as pd

df = pd.read_csv(
    'dataset/df_luis.csv'
)

# TOMAR MUESTRA

sample = df.sample(
    50000,
    random_state=42
)

# GUARDAR

sample.to_csv(

    'dataset/df_sample.csv',

    index=False

)

print("Dataset sample creado")