import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
import os
from pdf_functions import add_title, add_heading, add_text, add_statistics_table, add_image_to_story


def perform_pca_analysis(csv_path='titanic_train.csv'):
    """
    Perform PCA analysis on Titanic dataset.
    
    Parameters:
    -----------
    csv_path : str
        Path to the Titanic CSV file
    
    Returns:
    --------
    dict : Dictionary containing analysis results
    """
    # Load dataset
    df = pd.read_csv(csv_path)
    
    # Define target column
    target_col = 'Survived'
    
    # Get number of unique values in target
    n_unique_target = df[target_col].nunique()
    print(f"Number of unique values in target (Survived): {n_unique_target}")
    
    # Decide on features to use
    # Exclude: PassengerId (ID), Name (text), Ticket (text), Cabin (many missing), Survived (target)
    # Include: Pclass, Sex, Age, SibSp, Parch, Fare, Embarked
    feature_cols = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
    
    # Prepare features
    X = df[feature_cols].copy()
    y = df[target_col].copy()
    
    # Handle categorical variables (Sex, Embarked)
    X = pd.get_dummies(X, columns=['Sex', 'Embarked'], drop_first=True)
    
    # Handle missing values
    imputer = SimpleImputer(strategy='mean')
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns, index=X.index)
    
    # Feature scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)
    X_scaled_df = pd.DataFrame(X_scaled, columns=X_imputed.columns, index=X_imputed.index)
    
    print(f"\nFeatures used: {list(X_scaled_df.columns)}")
    print(f"Number of features: {X_scaled_df.shape[1]}")
    
    # Perform PCA to find components for 90% variance
    pca_full = PCA()
    pca_full.fit(X_scaled)
    
    # Calculate cumulative explained variance
    cumsum_variance = np.cumsum(pca_full.explained_variance_ratio_)
    
    # Find minimum number of components for 90% variance
    n_components_90 = np.argmax(cumsum_variance >= 0.90) + 1
    variance_explained_90 = cumsum_variance[n_components_90 - 1]
    
    print(f"\nMinimum number of components for 90% variance: {n_components_90}")
    print(f"Variance explained with {n_components_90} components: {variance_explained_90:.4f}")
    
    # Perform PCA with n_components_90
    pca = PCA(n_components=n_components_90)
    X_pca = pca.fit_transform(X_scaled)
    
    # Create visualization of first two principal components
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='viridis', alpha=0.6, edgecolors='k', linewidth=0.5)
    plt.colorbar(scatter, label='Survived')
    plt.xlabel(f'First Principal Component (Explained Variance: {pca.explained_variance_ratio_[0]:.2%})')
    plt.ylabel(f'Second Principal Component (Explained Variance: {pca.explained_variance_ratio_[1]:.2%})')
    plt.title('PCA: Projection on First Two Principal Components')
    plt.grid(True, alpha=0.3)
    
    # Create images directory if it doesn't exist
    images_dir = 'images'
    os.makedirs(images_dir, exist_ok=True)
    
    # Save visualization
    plot_path = os.path.join(images_dir, 'pca_visualization.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # Create variance explained plot
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(cumsum_variance) + 1), cumsum_variance, 'bo-', linewidth=2, markersize=8)
    plt.axhline(y=0.90, color='r', linestyle='--', linewidth=2, label='90% Variance Threshold')
    plt.axvline(x=n_components_90, color='r', linestyle='--', linewidth=2)
    plt.xlabel('Number of Principal Components')
    plt.ylabel('Cumulative Explained Variance')
    plt.title('Cumulative Explained Variance by Number of Principal Components')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.ylim([0, 1.05])
    
    variance_plot_path = os.path.join(images_dir, 'pca_variance_plot.png')
    plt.savefig(variance_plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # Create summary statistics
    explained_variance_df = pd.DataFrame({
        'Component': range(1, len(pca_full.explained_variance_ratio_) + 1),
        'Explained Variance': pca_full.explained_variance_ratio_,
        'Cumulative Variance': cumsum_variance
    })
    
    # Summary statistics for first few components
    summary_stats = pd.DataFrame({
        'Component': range(1, min(10, len(pca_full.explained_variance_ratio_)) + 1),
        'Explained Variance': pca_full.explained_variance_ratio_[:min(10, len(pca_full.explained_variance_ratio_))],
        'Cumulative Variance': cumsum_variance[:min(10, len(cumsum_variance))]
    })
    
    return {
        'n_unique_target': n_unique_target,
        'feature_cols': list(X_scaled_df.columns),
        'n_features': X_scaled_df.shape[1],
        'n_components_90': n_components_90,
        'variance_explained_90': variance_explained_90,
        'explained_variance_ratio': pca_full.explained_variance_ratio_,
        'cumsum_variance': cumsum_variance,
        'summary_stats': summary_stats,
        'plot_path': plot_path,
        'variance_plot_path': variance_plot_path,
        'pca': pca,
        'X_pca': X_pca,
        'y': y
    }


def add_pca_analysis_to_report(story, csv_path='titanic_train.csv'):
    """
    Perform PCA analysis and add results to PDF report.
    
    Parameters:
    -----------
    story : list
        The PDF story list from main.py
    csv_path : str
        Path to the Titanic CSV file
    """
    # Perform analysis
    results = perform_pca_analysis(csv_path)
    
    # Add title
    add_title(story, "PCA Analysis: Dimensionality Reduction")
    
    # Add section about target
    add_heading(story, "Target Variable Analysis")
    add_text(story, f"Number of unique values in target (Survived): {results['n_unique_target']}")
    
    # Add section about features
    add_heading(story, "Features Used in Analysis")
    features_text = f"Selected features: {', '.join(results['feature_cols'])}"
    add_text(story, features_text)
    add_text(story, f"Total number of features (after encoding): {results['n_features']}")
    
    # Add section about PCA results
    add_heading(story, "PCA Results")
    add_text(story, f"Minimum number of principal components required to cover 90% of variance: {results['n_components_90']}")
    add_text(story, f"Variance explained with {results['n_components_90']} components: {results['variance_explained_90']:.4f} ({results['variance_explained_90']*100:.2f}%)")
    
    # Add summary statistics table
    add_heading(story, "Explained Variance by Component")
    # Prepare table data
    table_data = results['summary_stats'].copy()
    table_data['Explained Variance'] = table_data['Explained Variance'].apply(lambda x: f"{x:.4f} ({x*100:.2f}%)")
    table_data['Cumulative Variance'] = table_data['Cumulative Variance'].apply(lambda x: f"{x:.4f} ({x*100:.2f}%)")
    table_data.set_index('Component', inplace=True)
    add_statistics_table(story, table_data)
    
    # Add visualization
    add_heading(story, "Visualization: Projection on First Two Principal Components")
    add_text(story, "The following plot shows the data projected onto the first two principal components, colored by survival status.")
    if os.path.exists(results['plot_path']):
        add_image_to_story(story, results['plot_path'])
    
    # Add variance plot
    add_heading(story, "Cumulative Explained Variance")
    add_text(story, "The following plot shows how cumulative explained variance increases with the number of principal components.")
    if os.path.exists(results['variance_plot_path']):
        add_image_to_story(story, results['variance_plot_path'])
    
    # Add answer to question
    add_heading(story, "Answer to Question")
    answer_text = (
        f"What is the minimum number of principal components required to cover 90% of the variance "
        f"of the original (scaled) data?\n\n"
        f"Answer: {results['n_components_90']} principal components are required to explain at least "
        f"90% of the variance. With {results['n_components_90']} components, we explain "
        f"{results['variance_explained_90']*100:.2f}% of the total variance."
    )
    add_text(story, answer_text)
    
    print("\nPCA analysis completed and added to report!")


if __name__ == "__main__":
    # Test the analysis
    results = perform_pca_analysis()
    print("\nAnalysis completed successfully!")
    print(f"Results saved. Plot saved to: {results['plot_path']}")

