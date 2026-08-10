from pathlib import Path
import pickle, numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
BASE_DIR=Path(__file__).resolve().parents[1]
df=pd.read_csv(BASE_DIR/'data/used_cars.csv'); X=df.drop(columns=['listing_id','price_pkr']); y=df.price_pkr
_,X_test,_,y_test=train_test_split(X,y,test_size=.2,random_state=42)
with open(BASE_DIR/'models/car_price_model.pkl','rb') as f: model=pickle.load(f)
pred=model.predict(X_test); out=BASE_DIR/'notebooks/figures'; out.mkdir(exist_ok=True)
plt.figure(figsize=(8,6)); plt.scatter(y_test,pred,alpha=.6); lo=min(y_test.min(),pred.min()); hi=max(y_test.max(),pred.max()); plt.plot([lo,hi],[lo,hi],'--'); plt.title('Actual vs Predicted Car Prices'); plt.xlabel('Actual Price (PKR)'); plt.ylabel('Predicted Price (PKR)'); plt.tight_layout(); plt.savefig(out/'actual_vs_predicted_price.png',dpi=300); plt.close()
errors=y_test.values-pred
plt.figure(figsize=(8,5)); plt.hist(errors,bins=30); plt.axvline(0,linestyle='--'); plt.title('Distribution of Prediction Errors'); plt.xlabel('Actual - Predicted (PKR)'); plt.ylabel('Number of Cars'); plt.tight_layout(); plt.savefig(out/'prediction_error_distribution.png',dpi=300); plt.close()
r=X_test.copy(); r['actual_price_pkr']=y_test.values; r['predicted_price_pkr']=pred.round(0); r['error_pkr']=r.actual_price_pkr-r.predicted_price_pkr; r.to_csv(out/'prediction_results.csv',index=False)
print('Prediction visualizations complete.')
