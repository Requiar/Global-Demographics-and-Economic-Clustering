# Clustering Countries Streamlit App: Project Plan

## 1. Project Overview
Build an interactive Streamlit application in Python that applies clustering algorithms to group countries based on selected demographic and economic features. The goal is to discover and visualize similarities across nations.

## 2. Technical Stack
- **Framework:** Streamlit (for the interactive web app)
- **Data Manipulation:** Pandas, NumPy
- **Machine Learning:** Scikit-Learn (K-Means, DBSCAN, Hierarchical Clustering, PCA for dimensionality reduction)
- **Visualization:** Plotly Express (for interactive charts and global choropleth maps)

## 3. Application Architecture & Workflow

### Phase 1: Data Acquisition & Preprocessing
- **Dataset:** Use World Bank country data from https://data.worldbank.org/country. I will curate a diverse list of ~15 impactful indicators covering:
  - **Economy:** GDP per capita, Inflation rate, Trade (% of GDP), Foreign direct investment.
  - **Demographics & Health:** Life expectancy, Population density, Fertility rate, Infant mortality rate, % of Population ages 65 and above.
  - **Education & Infrastructure:** Literacy rate, Compulsory education duration, Access to electricity, Internet usage (% of population), CO2 emissions.
- **Cleaning:** Handle missing values (impute or drop) and clean country names to ensure geographical mapping works correctly.
- **Scaling:** Apply `StandardScaler` to numerical features because distance-based clustering algorithms are sensitive to feature scales.

### Phase 2: Streamlit User Interface Setup
- **Sidebar Controls:**
  - **Feature Selector:** Multiselect box allowing the user to choose which features to base the clustering on.
  - **Algorithm Selector:** Dropdown to choose the clustering algorithm (K-Means, DBSCAN, Agglomerative).
  - **Hyperparameter Tuning:** Sliders for algorithm parameters (e.g., number of clusters `k` for K-Means, `eps` or `min_samples` for DBSCAN).
- **Main View / Dashboard:**
  - Data preview table.
  - Visualization panels.
  - Interpretation metrics.

### Phase 3: Core Clustering Logic
- Dynamically filter the dataset based on the user's selected features.
- Scale the data on the fly.
- Fit the selected clustering model and predict cluster labels for each country.
- Append the cluster labels back to the original DataFrame for visualization.

### Phase 4: Visualization & Interpretation
- **Global Map (Choropleth):** Use `plotly.express.choropleth` to map the countries and color them by their assigned cluster label. This provides a direct geographical representation.
- **Scatter Plot (PCA/t-SNE):** If more than 2 features are selected, apply 2D PCA to visualize the clusters on a 2D scatter plot.
- **Cluster Profiles:** Display a grouped aggregate table (e.g., mean/median) showing the average feature values per cluster to help users interpret what each cluster represents (e.g., "High GDP, Low Population Growth").

### Phase 5: Additional Algorithms & UI Customization (Completed)
- Integrated Gaussian Mixture Model (GMM) directly into the app for soft probabilistic clustering.
- Added `KNNImputer` to provide K-Neighbors imputation for robust missing data handling.
- Overhauled the UI utilizing `st.markdown`, custom CSS, and Streamlit config (`.streamlit/config.toml`) to enforce a premium, dark-cyan monospace theme.
- Updated Plotly visualizations to use custom `custom_colors` mapping to ensure high contrast against the dark background.
- Interactivity: Added an interactive Year selection dropdown (2000-2023).
- Visualization: Added an interactive 3D toggle to the PCA scatter plot.
- Algorithm Stability: Implemented the **Hungarian Algorithm** (`scipy.optimize.linear_sum_assignment`) to perfectly map timeline cluster labels against 2022 reference labels so visual colors do not scramble when the timeline is scrubbed.

## 4. Execution Steps
1. **[X] Initialize Project:** Install dependencies, create `README.md`.
2. **[X] Data Preparation:** Access the World Bank API via `wbgapi`.
3. **[X] Draft App Framework:** Build main `app.py` script with dynamic timeline selection via dropdown.
4. **[X] Implement ML Pipeline:** Imputation (Mean/Median/KNN), Scaling, and Clustering (K-Means/DBSCAN/Agglomerative/GMM). Implement Hungarian overlap mapping for stable chronology colors.
5. **[X] Add Visuals:** Add Plotly interactive maps and a PCA 2D/3D toggle view.
6. **[X] Iterate & Polish:** Custom Dark Cyan CSS, Monospace styling, and final Github deployment.
