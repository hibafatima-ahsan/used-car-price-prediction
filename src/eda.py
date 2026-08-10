from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
BASE_DIR=Path(__file__).resolve().parents[1]
df=pd.read_csv(BASE_DIR/'data/used_cars.csv'); out=BASE_DIR/'notebooks/figures'; out.mkdir(exist_ok=True)
print('Shape:',df.shape); print('\nMissing values:\n',df.isnull().sum()); print('\nSummary:\n',df.describe())
plt.figure(figsize=(8,5)); plt.hist(df.price_pkr.dropna(),bins=30); plt.title('Used Car Price Distribution'); plt.xlabel('Price (PKR)'); plt.ylabel('Number of Cars'); plt.tight_layout(); plt.savefig(out/'price_distribution.png',dpi=300); plt.close()
plt.figure(figsize=(8,5)); plt.scatter(df.mileage_km,df.price_pkr,alpha=.5); plt.title('Mileage vs Car Price'); plt.xlabel('Mileage (km)'); plt.ylabel('Price (PKR)'); plt.tight_layout(); plt.savefig(out/'mileage_vs_price.png',dpi=300); plt.close()
bp=df.groupby('brand').price_pkr.median().sort_values(ascending=False)
plt.figure(figsize=(10,6)); plt.bar(bp.index,bp.values); plt.title('Median Car Price by Brand'); plt.xlabel('Brand'); plt.ylabel('Median Price (PKR)'); plt.xticks(rotation=45); plt.tight_layout(); plt.savefig(out/'price_by_brand.png',dpi=300); plt.close()
