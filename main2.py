import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================================
# 🔹 1. Ler o arquivo CSV
# ==========================================================
df = pd.read_csv('Stress_Dataset_br.csv')

# Remove espaços extras nos nomes das colunas (essencial!)
df.columns = df.columns.str.strip()

# Nome da coluna alvo (tipo de estresse)
col = 'Que tipo de estresse voce sente com mais frequencia?'

# ==========================================================
# 🔹 2. Limpeza e filtragem de dados
# ==========================================================
# Converter idade para número
df['Idade'] = pd.to_numeric(df.get('Idade'), errors='coerce')

# Considerar apenas idades entre 18 e 21 anos
df = df[(df['Idade'] >= 18) & (df['Idade'] <= 21)]

# === Identifica as colunas numéricas ===
numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()

# Remove colunas não desejadas (como gênero e idade, se quiser)
for c in ['Genero', 'Idade']:
    if c in numeric_cols:
        numeric_cols.remove(c)

# === Cria a coluna binária para identificar Angústia (Estresse Negativo) ===
df_corr = df.copy()
df_corr['Angustia (Estresse Negativo)'] = df_corr[col].apply(
    lambda x: 1 if isinstance(x, str) and 'angustia' in x.lower() else 0
)

# ==========================================================
# 🔹 3. Gráfico de pizza — distribuição de tipos de estresse
# ==========================================================
counts = df[col].value_counts().sort_index()
mean_age = df.groupby(col)['Idade'].mean().reindex(counts.index)
labels = [f"{idx}\nIdade média={age:.1f}" for idx, age in zip(counts.index, mean_age.values)]

fig, ax = plt.subplots(figsize=(8, 8))
ax.pie(counts.values, labels=labels, autopct='%1.1f%%', startangle=90, colors=plt.cm.tab20.colors)
ax.set_title('Distribuição por tipo de estresse (idade média)')
plt.tight_layout()
plt.show()

# ==========================================================
# 🔹 4. Histograma — idades em casos de estresse negativo
# ==========================================================
# Ajuste para o nome em português do tipo de estresse negativo
negative_stress = df[df[col].str.contains('negativo', case=False, na=False)]

age_stats = negative_stress['Idade'].describe()

plt.figure(figsize=(10, 6))
plt.hist(negative_stress['Idade'], bins=20, color='red', alpha=0.7)
plt.title('Distribuição de Idade em Casos de Estresse Negativo')
plt.xlabel('Idade')
plt.ylabel('Número de Casos')

stats_text = f'Média: {age_stats["mean"]:.1f}\nMediana: {age_stats["50%"]:.1f}\nDesvio padrão: {age_stats["std"]:.1f}'
plt.text(0.95, 0.95, stats_text, transform=plt.gca().transAxes,
         verticalalignment='top', horizontalalignment='right',
         bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# ==========================================================
# 🔹 5. Médias individuais de colunas numéricas (escala 1–5)
# ==========================================================
numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
numeric_cols = [c for c in numeric_cols if c not in ['Genero', 'Idade']]

medias_individuais = {}
for c in numeric_cols:
    valores = df[c][(df[c] >= 1) & (df[c] <= 5)]
    medias_individuais[c] = valores.mean()

media_final = sum(medias_individuais.values()) / len(medias_individuais)

plt.figure(figsize=(12, 6))
barras = plt.bar(list(medias_individuais.keys()), list(medias_individuais.values()), color='skyblue')
plt.title('Médias Individuais dos Valores (1–5) com Média Geral')
plt.ylabel('Média')
plt.ylim(0, 5)
plt.xticks(rotation=45, ha='right')

for barra in barras:
    altura = barra.get_height()
    plt.text(barra.get_x() + barra.get_width()/2., altura + 0.05, f'{altura:.2f}', ha='center', va='bottom')

plt.axhline(y=media_final, color='purple', linestyle='--', linewidth=2)
plt.text(len(medias_individuais) - 0.3, media_final + 0.1, f'Média Geral = {media_final:.2f}',
         color='purple', fontsize=11, fontweight='bold',
         ha='left', va='bottom',
         bbox=dict(facecolor='white', alpha=0.8, edgecolor='purple'))
plt.legend(['Média Geral'])
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# ==========================================================
# 🔹 6. Comparação: Estresse negativo x outros tipos
# ==========================================================
other_stress = df[~df[col].str.contains('negativo', case=False, na=False)]

medias_negativo = negative_stress[numeric_cols].mean()
medias_outros = other_stress[numeric_cols].mean()

comparativo = pd.DataFrame({
    'Estresse Negativo': medias_negativo,
    'Outros Tipos de Estresse': medias_outros
})

comparativo.plot(kind='bar', figsize=(12, 6), color=['red', 'gray'], alpha=0.8)
plt.title('Relação entre Estresse Negativo e Outras Variáveis Numéricas')
plt.ylabel('Média (escala 1–5)')
plt.xlabel('Variáveis')
plt.ylim(0, 5)
plt.xticks(rotation=45, ha='right')
plt.legend(title='Tipo de Estresse')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# ==========================================================
# 🔹 7. Correlação entre estresse negativo e variáveis numéricas
# ==========================================================
df_corr = df.copy()
df_corr['Angustia (Estresse Negativo)'] = df_corr[col].apply(
    lambda x: 1 if isinstance(x, str) and 'angustia' in x.lower() else 0
)
if not isinstance(numeric_cols, list):
    numeric_cols = list(numeric_cols)

cols_corr = numeric_cols + ['Angustia (Estresse Negativo)']
corr_matrix = df_corr[cols_corr].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", cbar=True)
plt.title('Mapa de Calor — Correlação entre Angústia e Variáveis Numéricas')
plt.tight_layout()
plt.show()

corr_target = corr_matrix['Angustia (Estresse Negativo)'].drop('Angustia (Estresse Negativo)').sort_values(ascending=True)

plt.figure(figsize=(10, 6))
sns.barplot(x=corr_target.values, y=corr_target.index, palette='coolwarm', orient='h')
plt.title('Correlação com Estresse Negativo (Angústia)')
plt.xlabel('Coeficiente de Correlação')
plt.ylabel('Variáveis Numéricas')
plt.axvline(0, color='black', linestyle='--', linewidth=1)

for i, v in enumerate(corr_target.values):
    plt.text(v + 0.01 if v > 0 else v - 0.05, i, f'{v:.2f}', color='black', va='center', fontweight='bold')

plt.tight_layout()
plt.show()
