from pathlib import Path
import pickle, pandas as pd
BASE_DIR=Path(__file__).resolve().parents[1]
with open(BASE_DIR/'models/car_price_model.pkl','rb') as f: model=pickle.load(f)
car={'brand':'Toyota','model':'Corolla','year':2021,'mileage_km':42000,'engine_cc':1800,
'fuel_type':'Petrol','transmission':'Automatic','condition':'Good','city':'Lahore','previous_owners':1}
price=model.predict(pd.DataFrame([car]))[0]
print(f'Estimated car price: PKR {price:,.0f}')
