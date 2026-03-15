import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# Step 1: Load the data
data_path = 'data/spotify_dataset.csv'
df = pd.read_csv(data_path)
print("Data loaded successfully. Shape:", df.shape)
print(df.head())

# Step 2: Data Preprocessing
print("\nData Info:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

# Drop rows with missing track_name or artist if any
df = df.dropna(subset=['track_name', 'track_artist'])

# Convert duration_ms to minutes for better understanding
df['duration_min'] = df['duration_ms'] / 60000
df = df.drop('duration_ms', axis=1)

# Select numerical features for clustering
features = ['danceability', 'energy', 'key', 'loudness', 'mode', 'speechiness', 'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo', 'duration_min']

# Handle any remaining NaNs in features
df[features] = df[features].fillna(df[features].mean())

# Step 3: Exploratory Data Analysis
print("\nDescriptive Statistics:")
print(df[features].describe())

# Correlation matrix
plt.figure(figsize=(12, 8))
corr = df[features].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Matrix of Audio Features')
plt.show()

# Distribution plots
fig, axes = plt.subplots(3, 4, figsize=(20, 15))
axes = axes.ravel()
for i, feature in enumerate(features):
    sns.histplot(df[feature], ax=axes[i], kde=True)
    axes[i].set_title(f'Distribution of {feature}')
plt.tight_layout()
plt.show()

# Box plots for genres
plt.figure(figsize=(15, 10))
for i, feature in enumerate(features[:6]):  # Plot first 6
    plt.subplot(2, 3, i+1)
    sns.boxplot(x='playlist_genre', y=feature, data=df)
    plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Step 4: Clustering
# Standardize the features
scaler = StandardScaler()
scaled_features = scaler.fit_transform(df[features])

# Determine optimal number of clusters using elbow method
wcss = []
for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(scaled_features)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), wcss, marker='o')
plt.title('Elbow Method for Optimal K')
plt.xlabel('Number of Clusters')
plt.ylabel('WCSS')
plt.show()

# Choose k=6 based on elbow (assuming from the plot)
k = 6
kmeans = KMeans(n_clusters=k, random_state=42)
df['cluster'] = kmeans.fit_predict(scaled_features)

# Silhouette score
sil_score = silhouette_score(scaled_features, df['cluster'])
print(f"\nSilhouette Score for {k} clusters: {sil_score}")

# Step 5: Visualize Clusters
# PCA for 2D visualization
pca = PCA(n_components=2)
pca_features = pca.fit_transform(scaled_features)
df['pca1'] = pca_features[:, 0]
df['pca2'] = pca_features[:, 1]

plt.figure(figsize=(10, 8))
sns.scatterplot(x='pca1', y='pca2', hue='cluster', data=df, palette='viridis')
plt.title('Clusters Visualized with PCA')
plt.show()

# Clusters by genre
plt.figure(figsize=(12, 8))
sns.countplot(x='playlist_genre', hue='cluster', data=df)
plt.title('Clusters Distribution by Genre')
plt.xticks(rotation=45)
plt.show()

# Step 6: Recommendation System
# Simple recommender: find songs in the same cluster
def recommend_songs(track_name, num_recommendations=5):
    if track_name not in df['track_name'].values:
        return "Track not found"
    track_cluster = df[df['track_name'] == track_name]['cluster'].values[0]
    similar_songs = df[df['cluster'] == track_cluster].sample(num_recommendations)
    return similar_songs[['track_name', 'track_artist', 'playlist_genre']]

# Example recommendation
example_track = df['track_name'].iloc[0]
print(f"\nRecommendations for '{example_track}':")
print(recommend_songs(example_track))

print("\nProject completed!")