import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans
import os
from pdf_functions import add_title, add_heading, add_text, add_statistics_table, add_image_to_story


def prepare_data_for_clustering(csv_path='titanic_train.csv'):
    """
    Prepare data for clustering (same preprocessing as PCA analysis).
    
    Parameters:
    -----------
    csv_path : str
        Path to the Titanic CSV file
    
    Returns:
    --------
    tuple : (X_scaled_df, X_pca, pca, scaler, imputer)
    """
    # Load dataset
    df = pd.read_csv(csv_path)
    
    # Decide on features to use (same as PCA analysis)
    feature_cols = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
    
    # Prepare features
    X = df[feature_cols].copy()
    
    # Handle categorical variables (Sex, Embarked)
    X = pd.get_dummies(X, columns=['Sex', 'Embarked'], drop_first=True)
    
    # Handle missing values
    imputer = SimpleImputer(strategy='mean')
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns, index=X.index)
    
    # Feature scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)
    X_scaled_df = pd.DataFrame(X_scaled, columns=X_imputed.columns, index=X_imputed.index)
    
    # Perform PCA to reduce dimensionality (use same number of components as PCA analysis)
    # First, find components for 90% variance
    pca_full = PCA()
    pca_full.fit(X_scaled)
    cumsum_variance = np.cumsum(pca_full.explained_variance_ratio_)
    n_components_90 = np.argmax(cumsum_variance >= 0.90) + 1
    
    # Apply PCA with n_components_90
    pca = PCA(n_components=n_components_90)
    X_pca = pca.fit_transform(X_scaled)
    
    return X_scaled_df, X_pca, pca, scaler, imputer


def perform_clustering_analysis(csv_path='titanic_train.csv', n_clusters=2):
    """
    Perform KMeans clustering on PCA-reduced data.
    
    Parameters:
    -----------
    csv_path : str
        Path to the Titanic CSV file
    n_clusters : int
        Number of clusters for KMeans (default: 2)
    
    Returns:
    --------
    dict : Dictionary containing analysis results
    """
    # Prepare data
    X_scaled_df, X_pca, pca, scaler, imputer = prepare_data_for_clustering(csv_path)
    
    print(f"Data shape after PCA: {X_pca.shape}")
    print(f"Number of clusters: {n_clusters}")
    
    # Perform KMeans clustering on PCA-reduced data
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_pca)
    
    # Calculate cluster statistics
    unique_clusters, cluster_counts = np.unique(cluster_labels, return_counts=True)
    cluster_stats = pd.DataFrame({
        'Cluster': unique_clusters,
        'Number of Points': cluster_counts,
        'Percentage': (cluster_counts / len(cluster_labels) * 100).round(2)
    })
    
    print(f"\nCluster distribution:")
    print(cluster_stats)
    
    # Calculate inertia (within-cluster sum of squares)
    inertia = kmeans.inertia_
    print(f"\nInertia (within-cluster sum of squares): {inertia:.2f}")
    
    # Visualize data in projection on first two principal components, colored by clusters
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=cluster_labels, 
                         cmap='viridis', alpha=0.6, edgecolors='k', linewidth=0.5)
    
    # Plot cluster centers
    centers_2d = kmeans.cluster_centers_[:, :2]  # First two components
    plt.scatter(centers_2d[:, 0], centers_2d[:, 1], c='red', marker='x', 
               s=200, linewidths=3, label='Cluster Centers', zorder=10)
    
    plt.colorbar(scatter, label='Cluster')
    plt.xlabel(f'First Principal Component (Explained Variance: {pca.explained_variance_ratio_[0]:.2%})')
    plt.ylabel(f'Second Principal Component (Explained Variance: {pca.explained_variance_ratio_[1]:.2%})')
    plt.title(f'KMeans Clustering (n_clusters={n_clusters}) on PCA-Reduced Data')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Create images directory if it doesn't exist
    images_dir = 'images'
    os.makedirs(images_dir, exist_ok=True)
    
    # Save visualization
    plot_path = os.path.join(images_dir, 'clustering_visualization.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # Create comparison plot: clusters vs actual survival
    df = pd.read_csv(csv_path)
    y = df['Survived'].copy()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot 1: Clusters
    scatter1 = ax1.scatter(X_pca[:, 0], X_pca[:, 1], c=cluster_labels, 
                          cmap='viridis', alpha=0.6, edgecolors='k', linewidth=0.5)
    ax1.scatter(centers_2d[:, 0], centers_2d[:, 1], c='red', marker='x', 
               s=200, linewidths=3, label='Cluster Centers', zorder=10)
    ax1.set_xlabel(f'First Principal Component')
    ax1.set_ylabel(f'Second Principal Component')
    ax1.set_title(f'KMeans Clusters (n_clusters={n_clusters})')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    plt.colorbar(scatter1, ax=ax1, label='Cluster')
    
    # Plot 2: Actual Survival
    scatter2 = ax2.scatter(X_pca[:, 0], X_pca[:, 1], c=y, 
                          cmap='coolwarm', alpha=0.6, edgecolors='k', linewidth=0.5)
    ax2.set_xlabel(f'First Principal Component')
    ax2.set_ylabel(f'Second Principal Component')
    ax2.set_title('Actual Survival Status')
    ax2.grid(True, alpha=0.3)
    plt.colorbar(scatter2, ax=ax2, label='Survived')
    
    plt.tight_layout()
    comparison_plot_path = os.path.join(images_dir, 'clustering_comparison.png')
    plt.savefig(comparison_plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # Calculate cluster purity (how well clusters match survival)
    cluster_survival = pd.DataFrame({
        'Cluster': cluster_labels,
        'Survived': y.values
    })
    purity_stats = cluster_survival.groupby('Cluster')['Survived'].agg(['count', 'sum', 'mean']).reset_index()
    purity_stats.columns = ['Cluster', 'Total', 'Survived_Count', 'Survival_Rate']
    purity_stats['Survival_Rate'] = (purity_stats['Survival_Rate'] * 100).round(2)
    
    return {
        'n_clusters': n_clusters,
        'kmeans': kmeans,
        'cluster_labels': cluster_labels,
        'X_pca': X_pca,
        'pca': pca,
        'cluster_stats': cluster_stats,
        'purity_stats': purity_stats,
        'inertia': inertia,
        'plot_path': plot_path,
        'comparison_plot_path': comparison_plot_path,
        'centers_2d': centers_2d
    }


def add_clustering_analysis_to_report(story, csv_path='titanic_train.csv', n_clusters=2):
    """
    Perform clustering analysis and add results to PDF report.
    
    Parameters:
    -----------
    story : list
        The PDF story list from main.py
    csv_path : str
        Path to the Titanic CSV file
    n_clusters : int
        Number of clusters for KMeans (default: 2)
    """
    # Perform analysis
    results = perform_clustering_analysis(csv_path, n_clusters)
    
    # Add title
    add_title(story, "Cluster Analysis: KMeans Clustering")
    
    # Add section about method
    add_heading(story, "Clustering Method")
    add_text(story, f"KMeans clustering was performed on data with reduced dimensionality using PCA.")
    add_text(story, f"Number of clusters: {results['n_clusters']}")
    add_text(story, f"Note: In this case, we know to look for exactly 2 clusters, but in general cases, "
                    f"the optimal number of clusters would need to be determined using methods like "
                    f"the elbow method or silhouette analysis.")
    
    # Add section about cluster statistics
    add_heading(story, "Cluster Statistics")
    cluster_stats_table = results['cluster_stats'].copy()
    cluster_stats_table.set_index('Cluster', inplace=True)
    add_statistics_table(story, cluster_stats_table)
    
    # Add section about cluster quality
    add_heading(story, "Cluster Quality Metrics")
    add_text(story, f"Inertia (within-cluster sum of squares): {results['inertia']:.2f}")
    add_text(story, "Lower inertia indicates tighter clusters.")
    
    # Add purity statistics
    add_heading(story, "Cluster-Survival Relationship")
    add_text(story, "The following table shows the relationship between clusters and actual survival status:")
    purity_table = results['purity_stats'].copy()
    purity_table.set_index('Cluster', inplace=True)
    # Format the table for display
    purity_display = purity_table.copy()
    purity_display['Survival_Rate'] = purity_display['Survival_Rate'].apply(lambda x: f"{x:.2f}%")
    add_statistics_table(story, purity_display)
    
    # Add visualization
    add_heading(story, "Visualization: Clusters on First Two Principal Components")
    add_text(story, "The following plot shows the data projected onto the first two principal components, "
                    "colored according to the clusters obtained by KMeans. Red X markers indicate cluster centers.")
    if os.path.exists(results['plot_path']):
        add_image_to_story(story, results['plot_path'])
    
    # Add comparison visualization
    add_heading(story, "Comparison: Clusters vs Actual Survival")
    add_text(story, "The following comparison shows how the KMeans clusters relate to the actual survival status:")
    if os.path.exists(results['comparison_plot_path']):
        add_image_to_story(story, results['comparison_plot_path'])
    
    # Add summary
    add_heading(story, "Summary")
    summary_text = (
        f"KMeans clustering with {results['n_clusters']} clusters was successfully applied to the "
        f"PCA-reduced Titanic dataset. The visualization on the first two principal components shows "
        f"how the data points are grouped into clusters. The comparison with actual survival status "
        f"provides insight into how well the clusters align with the target variable."
    )
    add_text(story, summary_text)
    
    print("\nClustering analysis completed and added to report!")


if __name__ == "__main__":
    # Test the analysis
    results = perform_clustering_analysis()
    print("\nClustering analysis completed successfully!")
    print(f"Results saved. Plot saved to: {results['plot_path']}")

