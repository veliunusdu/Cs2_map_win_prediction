import pandas as pd
from pathlib import Path
r1=Path('data/processed/maps.csv')
r2=Path('data/processed/maps_clean.csv')
r3=Path('data/processed/map_level_results.csv')
r4=Path('data/processed/map_results_clean.csv')
print('maps.csv',r1.exists())
print('maps_clean.csv',r2.exists())
print('map_level_results.csv',r3.exists())
print('map_results_clean.csv',r4.exists())

df1=pd.read_csv(r1)
df2=pd.read_csv(r2)
df3=pd.read_csv(r3)
df4=pd.read_csv(r4)

print('maps.csv rows',len(df1))
print('maps_clean.csv rows',len(df2))
print('map_level_results.csv rows',len(df3))
print('map_results_clean.csv rows',len(df4))

for name, df in [('map_level_results', df3), ('map_results_clean', df4)]:
    if 'match_datetime_utc' in df.columns:
        df['date']=pd.to_datetime(df['match_datetime_utc'],errors='coerce')
    else:
        df['date']=pd.to_datetime(df['date'],errors='coerce')
    print(f'{name} date min {df.date.min()}, max {df.date.max()}')
    print(f'{name} years {sorted(df.date.dt.year.unique())}')
