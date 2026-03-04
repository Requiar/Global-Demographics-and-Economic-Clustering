import streamlit as st
import wbgapi as wb
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer, KNNImputer
from scipy.optimize import linear_sum_assignment

# --- Configuration & Styling ---
st.set_page_config(
    page_title="Global Country Clustering",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Set Streamlit theme dynamically
st.markdown(
    """
    <style>
        :root {
            --primary-color: #1565C0; /* Darker Blue/Cyan */
            --background-color: #0e1117;
            --secondary-background-color: #262730;
            --text-color: #fafafa;
            --font: monospace;
        }
        
        * {
            font-family: var(--font) !important;
        }
        
    </style>
    """,
    unsafe_allow_html=True
)

# Custom CSS to force the sidebar and main elements to look premium and override Streamlit defaults lightly
st.markdown("""
<style>
    /* Sleeker typography and spacing */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    
    /* Slightly customized sidebar */
    [data-testid="stSidebar"] {
        background-color: #1a1c23;
        border-right: 1px solid #2d3039;
    }
    
    /* Card-like styling for metric containers */
    [data-testid="stMetric"] {
        background-color: #1a1c23;
        border: 1px solid #2d3039;
        border-radius: 8px;
        padding: 15px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    /* Elegant headers */
    h1, h2, h3 {
        color: #E2E8F0;
        font-weight: 600;
        letter-spacing: -0.5px;
    }
    
    /* Subtle divider */
    hr {
        border-color: #2d3039;
        margin-top: 2rem;
        margin-bottom: 2rem;
    }
    
    /* Make the dataframe look nicer */
    div[data-testid="stDataFrame"] {
        border-radius: 8px;
        overflow: hidden;
        border: 1px solid #2d3039;
    }
</style>
""", unsafe_allow_html=True)

# --- Define Curated Indicators ---
# A diverse list of 15 features covering economy, demography, education, and infrastructure
INDICATORS = {
    # Economy
    'NY.GDP.PCAP.CD': 'GDP per Capita (USD)',
    'FP.CPI.TOTL.ZG': 'Inflation, consumer prices (%)',
    'BX.KLT.DINV.WD.GD.ZS': 'Foreign Direct Investment (% of GDP)',
    'NE.TRD.GNFS.ZS': 'Trade (% of GDP)',
    
    # Demographics & Health
    'SP.DYN.LE00.IN': 'Life Expectancy at Birth (years)',
    'EN.POP.DNST': 'Population Density (people/sq. km)',
    'SP.DYN.TFRT.IN': 'Fertility Rate (births per woman)',
    'SP.DYN.IMRT.IN': 'Infant Mortality Rate (per 1,000 live births)',
    'SP.POP.65UP.TO.ZS': 'Population ages 65 and above (% of total)',
    
    # Education & Infrastructure
    'SE.ADT.LITR.ZS': 'Literacy Rate, adult total (%)',
    'SE.COM.DURS': 'Compulsory education, duration (years)',
    'EG.ELC.ACCS.ZS': 'Access to electricity (% of population)',
    'IT.NET.USER.ZS': 'Individuals using the Internet (% of population)',
    'EN.ATM.CO2E.PC': 'CO2 emissions (metric tons per capita)',
    'SH.STA.SMSS.ZS': 'People using safely managed sanitation services (%)'
}

# --- Data Fetching Function ---
@st.cache_data(ttl=86400) # Cache for 24 hours
def load_data(year=2022):
    try:
        df = wb.data.DataFrame(INDICATORS.keys(), time=year, labels=True)
        df = df.rename(columns=INDICATORS)
        # Drop the "economy" code column if it exists as an index, we just need country names
        if 'Country' in df.columns:
             df = df.set_index('Country')
        return df
    except Exception as e:
        st.error(f"Error fetching data from World Bank API: {e}")
        return None

# --- Main Application Logic ---
def main():
    st.title("🌍 Global Country Clustering App")
    st.markdown("""
        **Discover how countries group together based on curated socio-economic and demographic data from the World Bank.**
        
        Use the sidebar to select the features you care about and choose a clustering algorithm. The map and scatter plot will update interactively.
    """)
    st.markdown("---")

    # --- Sidebar Controls ---
    st.sidebar.header("🛠️ Configuration")
    
    # Year Selection
    years_list = list(range(2023, 1999, -1)) # 2023 down to 2000
    selected_year = st.sidebar.selectbox(
        "Select Data Year", 
        options=years_list,
        index=years_list.index(2022) # Default to 2022
    )
    
    # Load Data
    with st.spinner(f"Fetching {selected_year} data from the World Bank API..."):
        df_raw = load_data(year=selected_year)

    if df_raw is None:
        st.stop()

    # Feature Selection
    selected_features = st.sidebar.multiselect(
        "Select Features for Clustering:",
        options=list(INDICATORS.values()),
        default=[
            'GDP per Capita (USD)', 
            'Life Expectancy at Birth (years)', 
            'Individuals using the Internet (% of population)'
        ],
        help="Select at least two features. Choosing more features provides a more comprehensive clustering."
    )

    if len(selected_features) < 2:
        st.warning("⚠️ Please select at least two features to perform clustering.")
        st.stop()

    # Algorithm Selection
    algorithm = st.sidebar.selectbox(
        "Select Clustering Algorithm:",
        ("K-Means", "Agglomerative (Hierarchical)", "DBSCAN", "Gaussian Mixture Model (GMM)")
    )

    # Hyperparameter Controls based on Algorithm
    st.sidebar.subheader("⚙️ Algorithm Parameters")
    
    if algorithm == "K-Means":
        n_clusters = st.sidebar.slider("Number of Clusters (k)", min_value=2, max_value=10, value=4)
        model = KMeans(n_clusters=n_clusters, random_state=42, n_init='auto')
    
    elif algorithm == "Agglomerative (Hierarchical)":
        n_clusters = st.sidebar.slider("Number of Clusters", min_value=2, max_value=10, value=4)
        linkage = st.sidebar.selectbox("Linkage Method", ("ward", "complete", "average", "single"))
        model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage)
    
    elif algorithm == "DBSCAN":
        st.sidebar.markdown("*Note: DBSCAN determines the number of clusters automatically and may classify some points as noise (-1).*")
        eps = st.sidebar.slider("Epsilon (eps radius)", min_value=0.1, max_value=5.0, value=1.5, step=0.1)
        min_samples = st.sidebar.slider("Minimum Samples", min_value=2, max_value=15, value=3)
        model = DBSCAN(eps=eps, min_samples=min_samples)
        
    elif algorithm == "Gaussian Mixture Model (GMM)":
        st.sidebar.markdown("*Note: GMM models clusters as probabilistic distributions rather than strict distances.*")
        n_clusters = st.sidebar.slider("Number of Components (Clusters)", min_value=2, max_value=10, value=4)
        covariance_type = st.sidebar.selectbox("Covariance Type", ("full", "tied", "diag", "spherical"))
        model = GaussianMixture(n_components=n_clusters, covariance_type=covariance_type, random_state=42)

    # Missing Data Handling
    st.sidebar.subheader("🧹 Data Preprocessing")
    impute_strategy = st.sidebar.selectbox(
        "Missing Value Strategy",
        ("Median", "Mean", "K-Neighbors", "Drop rows with missing data")
    )
    
    if impute_strategy == "K-Neighbors":
        n_neighbors = st.sidebar.slider("Imputation k-Neighbors", min_value=1, max_value=15, value=5)

    # --- Data Processing and Clustering ---
    df_selected = df_raw[selected_features].copy()
    
    # Handle Missing Values
    if impute_strategy == "Drop rows with missing data":
        df_clean = df_selected.dropna()
    elif impute_strategy == "K-Neighbors":
        imputer = KNNImputer(n_neighbors=n_neighbors)
        df_clean = pd.DataFrame(imputer.fit_transform(df_selected), index=df_selected.index, columns=df_selected.columns)
    else:
        imputer = SimpleImputer(strategy=impute_strategy.lower())
        df_clean = pd.DataFrame(imputer.fit_transform(df_selected), index=df_selected.index, columns=df_selected.columns)

    if len(df_clean) < 10:
        st.error("Too few countries remain after dropping missing values. Try a different strategy or select features with better data coverage.")
        st.stop()

    # Scaling
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(df_clean)

    # Fit Model and Predict
    try:
        cluster_labels = model.fit_predict(data_scaled)
        
        # --- Hungarian Algorithm for Cluster Alignment ---
        # When scrubbing years, algorithms randomly assign cluster IDs (0, 1, 2) to spatial groups. 
        # This causes the map colors to blink/shuffle wildly even if the actual spatial clusters are identical.
        # We align the current year's labels to the reference year (2022) to keep colors stable.
        
        if selected_year != 2022 and 'Cluster_Label' not in df_clean.columns:
            # We need to compute the 2022 reference clusters to align against
            with st.spinner("Aligning clusters to 2022 reference (Hungarian Algorithm)..."):
                df_ref = load_data(year=2022)
                if df_ref is not None:
                    df_ref_selected = df_ref[selected_features].copy()
                    
                    if impute_strategy == "Drop rows with missing data":
                        df_ref_clean = df_ref_selected.dropna()
                    elif impute_strategy == "K-Neighbors":
                        imputer_ref = KNNImputer(n_neighbors=n_neighbors)
                        df_ref_clean = pd.DataFrame(imputer_ref.fit_transform(df_ref_selected), index=df_ref_selected.index, columns=df_ref_selected.columns)
                    else:
                        imputer_ref = SimpleImputer(strategy=impute_strategy.lower())
                        df_ref_clean = pd.DataFrame(imputer_ref.fit_transform(df_ref_selected), index=df_ref_selected.index, columns=df_ref_selected.columns)
                    
                    # Only align countries that exist in both the reference year and the current year
                    common_countries = df_clean.index.intersection(df_ref_clean.index)
                    if len(common_countries) > 0:
                        ref_scaled = scaler.transform(df_ref_clean.loc[common_countries])
                        ref_labels = model.fit_predict(ref_scaled)
                        
                        current_labels_common = cluster_labels[df_clean.index.get_indexer(common_countries)]
                        
                        # Build a contingency table (cost matrix) mapping current labels to reference labels
                        # We want to maximize overlap, so we negate the counts for the linear sum assignment (which minimizes cost)
                        unique_current = np.unique(current_labels_common)
                        unique_ref = np.unique(ref_labels)
                        
                        # Handle noise (-1) separately, don't align it
                        unique_current = unique_current[unique_current != -1]
                        unique_ref = unique_ref[unique_ref != -1]
                        
                        cost_matrix = np.zeros((len(unique_current), len(unique_ref)))
                        for i, c_label in enumerate(unique_current):
                            for j, r_label in enumerate(unique_ref):
                                overlap = np.sum((current_labels_common == c_label) & (ref_labels == r_label))
                                cost_matrix[i, j] = -overlap
                                
                        row_ind, col_ind = linear_sum_assignment(cost_matrix)
                        
                        # Create a mapping dictionary
                        mapping = {}
                        for i, j in zip(row_ind, col_ind):
                            mapping[unique_current[i]] = unique_ref[j]
                            
                        # Apply mapping to ALL cluster labels for the current year
                        aligned_labels = np.copy(cluster_labels)
                        for i in range(len(aligned_labels)):
                            if aligned_labels[i] in mapping:
                                aligned_labels[i] = mapping[aligned_labels[i]]
                                
                        cluster_labels = aligned_labels

        df_clean['Cluster'] = cluster_labels
        # Make Cluster a string type for categorical coloring in Plotly
        df_clean['Cluster_Label'] = df_clean['Cluster'].apply(lambda x: 'Noise' if x == -1 else f'Cluster {x}')
    except ValueError as e:
         st.error(f"Error fitting the chosen algorithm: {e}")
         st.stop()
         

    # --- Metrics & Layout ---
    num_countries = len(df_clean)
    num_found_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Countries Analyzed", num_countries)
    col2.metric("Features Used", len(selected_features))
    col3.metric("Clusters Found", num_found_clusters)

    # --- Visualizations ---
    st.subheader("🗺️ Global Cluster Map")
    
    # Plotly Choropleth Map
    # Ensure country names match Plotly's internal mapping as best as possible. 
    # The world bank country index is fairly standard.
    # Define a premium, modern color palette
    custom_colors = ['#00d2ff', '#3a7bd5', '#ff9a9e', '#fecfef', '#a18cd1', '#fbc2eb', '#4facfe', '#00f2fe']
    noise_color = '#4A5568'
    
    # Ensure noise (Cluster -1) is always a gray-ish color if it exists
    unique_clusters = sorted(list(df_clean['Cluster_Label'].unique()))
    color_map = {}
    color_idx = 0
    for cl in unique_clusters:
        if cl == 'Noise':
            color_map[cl] = noise_color
        else:
            color_map[cl] = custom_colors[color_idx % len(custom_colors)]
            color_idx += 1

    fig_map = px.choropleth(
        df_clean.reset_index(),
        locations="Country",
        locationmode="country names",
        color="Cluster_Label",
        hover_name="Country",
        hover_data=selected_features,
        color_discrete_map=color_map,
        title="Countries Colored by Assigned Cluster",
        projection="natural earth"
    )
    
    fig_map.update_layout(
        geo=dict(
            showframe=False, 
            showcoastlines=True,
            coastlinecolor="#2d3039",
            projection_type='equirectangular', 
            bgcolor='rgba(0,0,0,0)',
            showland=True,
            landcolor="#1a1c23", # Dark base for lands not in dataset
            lakecolor="#0e1117"
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"r":0,"t":50,"l":0,"b":0},
        font=dict(color="#E2E8F0", family="Inter, sans-serif"),
        title_font=dict(size=20, color="#ffffff")
    )
    st.plotly_chart(fig_map, use_container_width=True)

    
    st.markdown("---")
    st.subheader("🌌 Cluster Dimensionality Reduction (PCA)")
    
    # 3D Option Toggle
    if len(selected_features) >= 3:
        pca_dimensions = st.radio("PCA View Dimensions", ("2D", "3D"), horizontal=True)
    else:
        pca_dimensions = "2D"
    
    # Apply PCA for 2D/3D visualization
    if len(selected_features) > 2:
        n_components = 3 if pca_dimensions == "3D" else 2
        pca = PCA(n_components=n_components)
        pca_result = pca.fit_transform(data_scaled)
        
        if pca_dimensions == "2D":
            df_pca = pd.DataFrame(data=pca_result, columns=['Principal Component 1', 'Principal Component 2'], index=df_clean.index)
            df_pca['Cluster_Label'] = df_clean['Cluster_Label']
            
            fig_pca = px.scatter(
                df_pca.reset_index(),
                x='Principal Component 1',
                y='Principal Component 2',
                color='Cluster_Label',
                hover_name='Country',
                title="2D PCA View of the Clusters",
                color_discrete_map=color_map,
                opacity=0.8
            )
            
            fig_pca.update_traces(marker=dict(size=10, line=dict(width=1, color='DarkSlateGrey')))
            fig_pca.update_layout(
                 paper_bgcolor="rgba(0,0,0,0)",
                 plot_bgcolor="rgba(0,0,0,0)",
                 font=dict(color="#E2E8F0", family="Inter, sans-serif"),
                 title_font=dict(size=20, color="#ffffff"),
                 xaxis=dict(showgrid=True, gridcolor='#2d3039', zerolinecolor='#4A5568'),
                 yaxis=dict(showgrid=True, gridcolor='#2d3039', zerolinecolor='#4A5568')
            )
            st.plotly_chart(fig_pca, use_container_width=True)
            
        else:
            df_pca = pd.DataFrame(data=pca_result, columns=['Principal Component 1', 'Principal Component 2', 'Principal Component 3'], index=df_clean.index)
            df_pca['Cluster_Label'] = df_clean['Cluster_Label']
            
            fig_pca = px.scatter_3d(
                df_pca.reset_index(),
                x='Principal Component 1',
                y='Principal Component 2',
                z='Principal Component 3',
                color='Cluster_Label',
                hover_name='Country',
                title="3D PCA View of the Clusters",
                color_discrete_map=color_map,
                opacity=0.8
            )
            
            fig_pca.update_traces(marker=dict(size=6, line=dict(width=0.5, color='DarkSlateGrey')))
            fig_pca.update_layout(
                 paper_bgcolor="rgba(0,0,0,0)",
                 plot_bgcolor="rgba(0,0,0,0)",
                 font=dict(color="#E2E8F0", family="Inter, sans-serif"),
                 title_font=dict(size=20, color="#ffffff"),
                 scene=dict(
                    xaxis=dict(showgrid=True, gridcolor='#2d3039', zerolinecolor='#4A5568', backgroundcolor='rgba(0,0,0,0)'),
                    yaxis=dict(showgrid=True, gridcolor='#2d3039', zerolinecolor='#4A5568', backgroundcolor='rgba(0,0,0,0)'),
                    zaxis=dict(showgrid=True, gridcolor='#2d3039', zerolinecolor='#4A5568', backgroundcolor='rgba(0,0,0,0)')
                 )
            )
            st.plotly_chart(fig_pca, use_container_width=True)

        st.caption(f"*Explained Variance by {n_components} Components: {sum(pca.explained_variance_ratio_):.2%}*")
    elif len(selected_features) == 2:
        st.info("Showing direct 2D scatter plot since exactly 2 features are selected.")
        fig_scatter = px.scatter(
            df_clean.reset_index(),
            x=selected_features[0],
            y=selected_features[1],
             color='Cluster_Label',
            hover_name='Country',
             color_discrete_sequence=px.colors.qualitative.Pastel
        )
        fig_scatter.update_layout(
             paper_bgcolor="rgba(0,0,0,0)",
             plot_bgcolor="rgba(0,0,0,0)",
             font=dict(color="#E2E8F0")
        )
        st.plotly_chart(fig_scatter, use_container_width=True)


    # --- Cluster Profiles Table ---
    st.markdown("---")
    st.subheader("📊 Average Feature Values per Cluster")
    st.write("Use this table to interpret what characteristics define each cluster.")
    
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
    # Group by cluster and calculate median/mean
    cluster_profiles = df_clean.groupby('Cluster_Label')[selected_features].median()
    
    st.dataframe(cluster_profiles.style.highlight_max(axis=0, color='#2e7d32').highlight_min(axis=0, color='#c62828'))
    
    # Option to view raw data
    with st.expander("View Underlying Country Data"):
        st.dataframe(df_clean.sort_values(by="Cluster_Label"))


if __name__ == "__main__":
    main()
