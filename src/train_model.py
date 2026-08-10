from pathlib import Path
import pickle, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR=Path(__file__).resolve().parents[1]
df=pd.read_csv(BASE_DIR/'data/used_cars.csv')
X=df.drop(columns=['listing_id','price_pkr']); y=df['price_pkr']
num=['year','mileage_km','engine_cc','previous_owners']
cat=['brand','model','fuel_type','transmission','condition','city']

pre=ColumnTransformer([
 ('num',SimpleImputer(strategy='median'),num),
 ('cat',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore'))]),cat)
])
pipe=Pipeline([('preprocessor',pre),('model',RandomForestRegressor(n_estimators=250,max_depth=18,min_samples_leaf=2,random_state=42,n_jobs=-1))])
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42)
pipe.fit(Xtr,ytr); p=pipe.predict(Xte)
print(f'MAE: PKR {mean_absolute_error(yte,p):,.0f}')
print(f'RMSE: PKR {np.sqrt(mean_squared_error(yte,p)):,.0f}')
print(f'R2: {r2_score(yte,p):.3f}')
with open(BASE_DIR/'models/car_price_model.pkl','wb') as f: pickle.dump(pipe,f)
