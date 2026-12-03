import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
from pathlib import Path

ROOT = Path(__file__).parent.parent
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

st.set_page_config(page_title="NYC School Performance", layout="wide", page_icon="🎓")
st.title("🎓 NYC School Performance Dashboard")
st.caption("2019 · Regents Exams + Graduation Rates + Attendance · NYC Open Data")

@st.cache_data
def load():
    df = pd.read_csv(ROOT / 'data/cleaned/joined_2019.csv')
    grad = df.dropna(subset=['pct_grads'])
    return df, grad

df, grad = load()

borough_map = {'01': 'Manhattan', '02': 'Manhattan', '03': 'Manhattan', '04': 'Manhattan',
               '05': 'Manhattan', '06': 'Manhattan', '07': 'Bronx', '08': 'Bronx',
               '09': 'Bronx', '10': 'Bronx', '11': 'Bronx', '12': 'Bronx',
               '13': 'Brooklyn', '14': 'Brooklyn', '15': 'Brooklyn', '16': 'Brooklyn',
               '17': 'Brooklyn', '18': 'Brooklyn', '19': 'Brooklyn', '20': 'Brooklyn',
               '21': 'Brooklyn', '22': 'Brooklyn', '23': 'Brooklyn', '32': 'Brooklyn',
               '24': 'Queens', '25': 'Queens', '26': 'Queens', '27': 'Queens',
               '28': 'Queens', '29': 'Queens', '30': 'Queens', '31': 'Queens'}

df['borough'] = df['dbn'].str[:2].map(borough_map)
grad['borough'] = grad['dbn'].str[:2].map(borough_map)

# --- Sidebar ---
st.sidebar.header("Filters")
boroughs = [b for b in ['Manhattan', 'Bronx', 'Brooklyn', 'Queens'] if b in df['borough'].unique()]
selected = st.sidebar.multiselect("Borough", boroughs, default=boroughs)
df_f = df[df['borough'].isin(selected)]
grad_f = grad[grad['borough'].isin(selected)]

# --- Metrics ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Schools", len(df_f))
col2.metric("Avg Absence Rate", f"{df_f['absence_rate'].mean():.1f}%")
col3.metric("Avg Grad Rate", f"{grad_f['pct_grads'].mean():.1f}%")
col4.metric("Absence vs Grad r", "-0.834")

def dark_fig(w=10, h=4):
    fig, ax = plt.subplots(figsize=(w, h), facecolor='#0f1117')
    ax.set_facecolor('#1c1f2e')
    ax.tick_params(colors='white')
    ax.spines[:].set_visible(False)
    return fig, ax

# --- Absence vs Graduation ---
st.subheader("Absence Rate vs Graduation Rate")
st.caption("r = -0.834 — the core finding of this project")
fig, ax = dark_fig()
sc = ax.scatter(grad_f['absence_rate'], grad_f['pct_grads'], c=grad_f['pct_grads'],
                cmap='RdYlGn', alpha=0.6, s=20)
m, b = np.polyfit(grad_f['absence_rate'], grad_f['pct_grads'], 1)
x = np.linspace(grad_f['absence_rate'].min(), grad_f['absence_rate'].max(), 100)
ax.plot(x, m * x + b, color='white', linewidth=1.5)
ax.set_xlabel("Absence Rate %", color='white')
ax.set_ylabel("Graduation Rate %", color='white')
plt.colorbar(sc, ax=ax).ax.yaxis.set_tick_params(color='white')
st.pyplot(fig)

# --- Borough comparison ---
col_a, col_b = st.columns(2)

with col_a:
    st.subheader("Regents Pass Rate by Borough")
    bor_reg = df_f.groupby('borough')['pass_rate_65'].mean().sort_values(ascending=False)
    fig2, ax2 = dark_fig(5, 3)
    bars = ax2.bar(bor_reg.index, bor_reg.values, color='#4cc9f0')
    ax2.bar_label(bars, fmt='%.1f%%', color='white', padding=3)
    ax2.set_ylabel("Avg Pass Rate %", color='white')
    st.pyplot(fig2)

with col_b:
    st.subheader("Graduation Rate by Borough")
    bor_grad = grad_f.groupby('borough')['pct_grads'].mean().sort_values(ascending=False)
    fig3, ax3 = dark_fig(5, 3)
    bars3 = ax3.bar(bor_grad.index, bor_grad.values, color='#06d6a0')
    ax3.bar_label(bars3, fmt='%.1f%%', color='white', padding=3)
    ax3.set_ylabel("Avg Grad Rate %", color='white')
    st.pyplot(fig3)

# --- Absence vs Avg Score ---
st.subheader("Absence Rate vs Avg Regents Score")
st.caption(f"r = {np.corrcoef(df_f['absence_rate'], df_f['avg_score'])[0,1]:.3f}")
fig4, ax4 = dark_fig()
ax4.scatter(df_f['absence_rate'], df_f['avg_score'], color='#ff4d6d', alpha=0.5, s=15)
m4, b4 = np.polyfit(df_f['absence_rate'], df_f['avg_score'], 1)
x4 = np.linspace(df_f['absence_rate'].min(), df_f['absence_rate'].max(), 100)
ax4.plot(x4, m4 * x4 + b4, color='white', linewidth=1.5)
ax4.set_xlabel("Absence Rate %", color='white')
ax4.set_ylabel("Avg Regents Score", color='white')
st.pyplot(fig4)

# --- ML Model ---
st.subheader("🤖 Predicting Graduation Rate")
st.caption("Random Forest vs Linear Regression — features: absence rate, avg score, pass rates")

features = ['absence_rate', 'avg_score', 'pass_rate_65', 'pass_rate_80']
ml = grad_f.dropna(subset=features)
X = ml[features]
y = ml['pct_grads']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

lr = LinearRegression().fit(X_train, y_train)
rf = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_train, y_train)

mc1, mc2, mc3, mc4 = st.columns(4)
mc1.metric("Linear R²", f"{r2_score(y_test, lr.predict(X_test)):.3f}")
mc2.metric("Random Forest R²", f"{r2_score(y_test, rf.predict(X_test)):.3f}")
mc3.metric("Linear MAE", f"{mean_absolute_error(y_test, lr.predict(X_test)):.2f}%")
mc4.metric("Random Forest MAE", f"{mean_absolute_error(y_test, rf.predict(X_test)):.2f}%")

col_c, col_d = st.columns(2)

with col_c:
    st.subheader("Feature Importance")
    imps = pd.Series(rf.feature_importances_, index=features).sort_values()
    fig5, ax5 = dark_fig(5, 3)
    ax5.barh(imps.index, imps.values, color='#4cc9f0')
    ax5.set_xlabel("Importance", color='white')
    st.pyplot(fig5)

with col_d:
    st.subheader("Actual vs Predicted")
    preds = rf.predict(X_test)
    fig6, ax6 = dark_fig(5, 3)
    ax6.scatter(y_test, preds, color='#ff4d6d', alpha=0.6, s=15)
    lims = [min(y_test.min(), preds.min()), max(y_test.max(), preds.max())]
    ax6.plot(lims, lims, color='white', linewidth=1, linestyle='--')
    ax6.set_xlabel("Actual Grad Rate %", color='white')
    ax6.set_ylabel("Predicted Grad Rate %", color='white')
    st.pyplot(fig6)

# --- Bottom table ---
st.subheader("School Data Table")
st.dataframe(grad_f[['dbn', 'borough', 'absence_rate', 'avg_score', 'pass_rate_65', 'pct_grads', 'pct_dropout']]
             .sort_values('absence_rate', ascending=False).reset_index(drop=True),
             use_container_width=True)
