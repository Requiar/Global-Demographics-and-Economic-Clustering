# Global Country Clustering App 🌍

An interactive Streamlit web application that uses machine learning algorithms to group countries based on curated demographic, economic, and health Data from the World Bank.

## Features
- **Live Data Fetching:** Directly queries the World Bank API via `wbgapi` for the most recent data (spanning 2000-2023).
- **Interactive Year Timeline:** Use the dropdown selector to look through two decades of historical data and see how global clusters shift over time.
- **Multiple Algorithms:** Choose between K-Means, DBSCAN, Agglomerative Clustering, and Gaussian Mixture Models (GMM).
- **Intelligent Cluster Alignment:** Utilizes the Hungarian Algorithm (Linear Sum Assignment) to map historical clusters to a reference year (2022) so color representations and cluster meanings remain stable when scrubbing across the timeline.
- **Dimensionality Reduction:** View the high-dimensional clusters on a 2D or interactive 3D PCA scatter plot.
- **Robust Preprocessing:** Handles missing/unreported country data via Mean, Median, or K-Nearest Neighbors (KNN) imputation.
- **Premium UI:** Designed with a sleek Dark Cyan aesthetic, monospace typography, and Plotly interactive global Choropleth maps.

## Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Requiar/Global-Demographics-and-Economic-Clustering.git
   cd Global-Demographics-and-Economic-Clustering
   ```

2. **Install the required dependencies:**
   Ensure you have Python 3.8+ installed. It is recommended to use a virtual environment.
   ```bash
   pip install streamlit wbgapi pandas numpy plotly scikit-learn scipy
   ```

3. **Run the application:**
   ```bash
   streamlit run app.py
   ```

## Dataset
The application connects automatically to the [World Bank Open Data](https://data.worldbank.org/) repository and pulls ~15 key indicators including:
*   GDP per Capita (USD)
*   Life Expectancy at Birth
*   Population Density
*   Fertility Rate
*   Trade (% of GDP)
*   CO2 Emissions
*   ...and more.
