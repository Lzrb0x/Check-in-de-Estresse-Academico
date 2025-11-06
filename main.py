# Importação das bibliotecas necessárias
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# 🔹 1. Leitura e preparação dos dados
# ============================================================

# Lê o arquivo CSV contendo o conjunto de dados sobre estresse
df = pd.read_csv('Stress_Dataset.csv')

# Define a coluna que contém o tipo de estresse relatado pelos participantes
col = 'Which type of stress do you primarily experience?'

# Converte a coluna 'Age' para numérica, ignorando valores inválidos
df['Age'] = pd.to_numeric(df.get('Age'), errors='coerce')

# Filtra apenas participantes entre 18 e 21 anos
df = df[(df['Age'] >= 18) & (df['Age'] <= 21)]

# ============================================================
# 🔹 2. Gráfico de pizza — distribuição dos tipos de estresse
# ============================================================

# Conta quantas pessoas relataram cada tipo de estresse
counts = df[col].value_counts().sort_index()

# Calcula a idade média de cada grupo de estresse
mean_age = df.groupby(col)['Age'].mean().reindex(counts.index)

# Cria rótulos personalizados com nome do estresse e idade média
labels = [f"{idx}\nIdade média={age:.1f}" for idx, age in zip(counts.index, mean_age.values)]

# Cria o gráfico de pizza
fig, ax = plt.subplots(figsize=(8, 8))
ax.pie(counts.values, labels=labels, autopct='%1.1f%%', startangle=90, colors=plt.cm.tab20.colors)
ax.set_title('Distribuição por tipo de stress (idade média)')
plt.tight_layout()
plt.show()

# ============================================================
# 🔹 3. Gráfico de histograma — idade e estresse negativo
# ============================================================

# Filtra apenas os casos de "Distress" (estresse negativo)
negative_stress = df[df[col] == 'Distress (Negative Stress) - Stress that causes anxiety and impairs well-being.']

# Calcula estatísticas descritivas (média, mediana, desvio padrão)
age_stats = negative_stress['Age'].describe()

# Cria histograma da distribuição de idades entre pessoas com estresse negativo
plt.hist(negative_stress['Age'], bins=20, color='red', alpha=0.7)
plt.title('Distribuição de Idade em Casos de Estresse Negativo (Distress)')
plt.xlabel('Idade')
plt.ylabel('Número de Casos')

# Mostra as estatísticas no canto superior direito
stats_text = f'Média: {age_stats["mean"]:.1f}\nMediana: {age_stats["50%"]:.1f}\nDesvio padrão: {age_stats["std"]:.1f}'
plt.text(0.95, 0.95, stats_text, transform=plt.gca().transAxes,
         verticalalignment='top', horizontalalignment='right',
         bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# ============================================================
# 🔹 4. Cálculo e gráfico das médias individuais (1 a 5)
# ============================================================

# Seleciona apenas as colunas numéricas do dataset
numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns

# Remove colunas que não fazem parte da escala de 1–5
numeric_cols = [c for c in numeric_cols if c not in ['Gender', 'Age']]

# Calcula a média de cada variável dentro do intervalo 1–5
medias_individuais = {}
for c in numeric_cols:
    valores = df[c][(df[c] >= 1) & (df[c] <= 5)]
    medias_individuais[c] = valores.mean()

# Calcula a média geral de todas as variáveis
media_final = sum(medias_individuais.values()) / len(medias_individuais)

# Cria gráfico de barras das médias individuais
plt.figure(figsize=(12, 6))
barras = plt.bar(list(medias_individuais.keys()), list(medias_individuais.values()), color='skyblue')
plt.title('Médias Individuais dos Valores (1–5) com Média Geral')
plt.ylabel('Média')
plt.ylim(0, 5)
plt.xticks(rotation=45, ha='right')

# Mostra o valor acima de cada barra
for barra in barras:
    altura = barra.get_height()
    plt.text(barra.get_x() + barra.get_width()/2., altura + 0.05, f'{altura:.2f}', ha='center', va='bottom')

# Linha e texto da média geral
plt.axhline(y=media_final, color='purple', linestyle='--', linewidth=2)
plt.text(len(medias_individuais) - 0.3, media_final + 0.1, f'Média Geral = {media_final:.2f}',
         color='purple', fontsize=11, fontweight='bold',
         ha='left', va='bottom',
         bbox=dict(facecolor='white', alpha=0.8, edgecolor='purple'))
plt.legend(['Média Geral'])
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# ============================================================
# 🔹 5. Comparativo entre estresse negativo e outros tipos
# ============================================================

# Divide o dataset em dois grupos: estresse negativo e outros
negative_stress = df[df[col] == 'Distress (Negative Stress) - Stress that causes anxiety and impairs well-being.']
other_stress = df[df[col] != 'Distress (Negative Stress) - Stress that causes anxiety and impairs well-being.']

# Calcula a média de cada variável numérica para ambos os grupos
medias_negativo = negative_stress[numeric_cols].mean()
medias_outros = other_stress[numeric_cols].mean()

# Cria um DataFrame comparativo
comparativo = pd.DataFrame({
    'Estresse Negativo': medias_negativo,
    'Outros Tipos de Estresse': medias_outros
})

# Gráfico de barras comparando as médias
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

# ============================================================
# 🔹 6. Mapa de calor de correlação
# ============================================================

# Cria uma cópia do DataFrame para análise de correlação
df_corr = df.copy()

# Cria uma coluna binária: 1 para estresse negativo, 0 para os demais
df_corr['Negative_Stress'] = df_corr[col].apply(
    lambda x: 1 if x == 'Distress (Negative Stress) - Stress that causes anxiety and impairs well-being.' else 0
)

# Calcula a matriz de correlação entre as variáveis e o estresse negativo
corr_matrix = df_corr[numeric_cols + ['Negative_Stress']].corr()

# Gera o mapa de calor
plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", cbar=True)
plt.title('Mapa de Calor — Correlação entre Estresse Negativo e Variáveis Numéricas')
plt.tight_layout()
plt.show()

# ============================================================
# 🔹 7. Correlação individual com o estresse negativo
# ============================================================

# Seleciona apenas a correlação de cada variável com o estresse negativo
corr_target = corr_matrix['Negative_Stress'].drop('Negative_Stress').sort_values(ascending=True)

# Cria gráfico de barras horizontal mostrando o coeficiente de correlação
plt.figure(figsize=(10, 6))
sns.barplot(x=corr_target.values, y=corr_target.index, palette='coolwarm', orient='h')

plt.title('Correlação com Estresse Negativo (Distress)')
plt.xlabel('Coeficiente de Correlação')
plt.ylabel('Variáveis Numéricas')
plt.axvline(0, color='black', linestyle='--', linewidth=1)

# Adiciona o valor numérico ao lado de cada barra
for i, v in enumerate(corr_target.values):
    plt.text(v + 0.01 if v > 0 else v - 0.05, i, f'{v:.2f}', color='black', va='center', fontweight='bold')

plt.tight_layout()
plt.show()
