import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
from PIL import Image
import joblib

# Add utils to path
sys.path.append(os.path.dirname(__file__))

from utils.data_processor import DataProcessor
from utils.model_trainer import ModelTrainer
from utils.visualizer import Visualizer

# Page configuration
st.set_page_config(
    page_title="Crop Yield Estimation Using Agriculture and Weather Parameters",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #2E7D32;
        text-align: center;
        font-weight: bold;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #558B2F;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #F1F8E9;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #4CAF50;
    }
    .info-box {
        background-color: #E8F5E9;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border: 1px solid #4CAF50;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
        border-radius: 0.5rem;
        padding: 0.5rem 2rem;
    }
    .stButton>button:hover {
        background-color: #45a049;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
if 'df_original' not in st.session_state:
    st.session_state.df_original = None
if 'df_processed' not in st.session_state:
    st.session_state.df_processed = None
if 'models_trained' not in st.session_state:
    st.session_state.models_trained = False
if 'trainer' not in st.session_state:
    st.session_state.trainer = None
if 'processor' not in st.session_state:
    st.session_state.processor = DataProcessor()
if 'visualizer' not in st.session_state:
    st.session_state.visualizer = Visualizer()

# Sidebar navigation
st.sidebar.title("🌾 Navigation")
page = st.sidebar.radio(
    "Select Page:",
    ["🏠 Home", "📊 Data Upload & Preview", "📈 EDA Dashboard", 
     "🤖 Model Training", "🎯 Single Prediction", "📦 Batch Prediction"]
)

# Helper functions
def load_default_data():
    """Load the default Telangana dataset"""
    try:
        default_path = 'data/telangana_dataset.xlsx'
        if os.path.exists(default_path):
            processor = st.session_state.processor
            df = processor.load_data(default_path)
            st.session_state.df_original = df
            st.session_state.data_loaded = True
            return df, None
        else:
            return None, "Default dataset not found. Please upload your own data."
    except Exception as e:
        return None, f"Error loading default data: {str(e)}"

def display_image_if_exists(image_path, caption="", width=None):
    """Display image if it exists"""
    if os.path.exists(image_path):
        try:
            img = Image.open(image_path)
            if width:
                st.image(img, caption=caption, use_column_width=False, width=width)
            else:
                st.image(img, caption=caption, use_column_width=True)
            return True
        except Exception as e:
            st.warning(f"Could not display {caption}: {str(e)}")
            return False
    return False

# ============================================================================
# PAGE 1: HOME
# ============================================================================
if page == "🏠 Home":
    st.markdown('<h1 class="main-header">🌾 Crop Yield Prediction System</h1>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("""
        <div class="info-box">
        <h3 style="text-align: center; color: #2E7D32;">Welcome to the Agricultural Intelligence Platform</h3>
        <p style="text-align: center; font-size: 1.1rem;">
        A comprehensive machine learning solution for predicting crop yields in Telangana districts 
        based on agricultural and meteorological data.
        </p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Features section
    st.markdown('<h2 class="sub-header">🎯 Key Features</h2>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        ### 📊 Data Management
        - Upload CSV/Excel datasets
        - Data preview and statistics
        - Automatic data cleaning
        - Outlier detection and treatment
        """)
    
    with col2:
        st.markdown("""
        ### 📈 Exploratory Data Analysis
        - Correlation heatmaps
        - Distribution visualizations
        - Feature relationships
        - Categorical analysis
        """)
    
    with col3:
        st.markdown("""
        ### 🤖 Machine Learning
        - Random Forest Regressor
        - XGBoost Regressor
        - Gradient Boosting Regressor
        - Performance comparison
        """)
    
    st.markdown("---")
    
    # Dataset information
    st.markdown('<h2 class="sub-header">📋 Dataset Information</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        #### Input Features:
        - **Geographic**: State, District
        - **Temporal**: Year, Season
        - **Agricultural**: Crop type, Area, Production
        - **Meteorological**: Temperature, Rainfall, Humidity
        """)
    
    with col2:
        st.markdown("""
        #### Target Variable:
        - **Yield**: Crop yield (kg/hectare)
        
        #### Models Metrics:
        - Mean Absolute Error (MAE)
        - Root Mean Squared Error (RMSE)
        - R² Score
        """)
    
    st.markdown("---")
    
    # Quick start guide
    st.markdown('<h2 class="sub-header">🚀 Quick Start Guide</h2>', unsafe_allow_html=True)
    
    st.markdown("""
    1. **📊 Data Upload & Preview**: Upload your dataset or use the default Telangana data
    2. **📈 EDA Dashboard**: Explore data distributions, correlations, and patterns
    3. **🤖 Model Training**: Train multiple ML models and compare their performance
    4. **🎯 Single Prediction**: Predict yield for individual crop scenarios
    5. **📦 Batch Prediction**: Upload multiple records and get predictions in bulk
    """)
    
    st.markdown("---")
    
    # System status
    st.markdown('<h2 class="sub-header">💡 System Status</h2>', unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        status_icon = "✅" if st.session_state.data_loaded else "❌"
        st.metric("Data Loaded", status_icon)
    
    with col2:
        data_shape = st.session_state.df_original.shape if st.session_state.data_loaded else (0, 0)
        st.metric("Rows × Columns", f"{data_shape[0]} × {data_shape[1]}")
    
    with col3:
        model_icon = "✅" if st.session_state.models_trained else "❌"
        st.metric("Models Trained", model_icon)
    
    with col4:
        plots_count = len([f for f in os.listdir('eda_plots') if f.endswith('.png')]) if os.path.exists('eda_plots') else 0
        st.metric("EDA Plots Generated", plots_count)

# ============================================================================
# PAGE 2: DATA UPLOAD & PREVIEW
# ============================================================================
elif page == "📊 Data Upload & Preview":
    st.markdown('<h1 class="main-header">📊 Data Upload & Preview</h1>', unsafe_allow_html=True)
    
    # Data source selection
    st.markdown('<h2 class="sub-header">Select Data Source</h2>', unsafe_allow_html=True)
    
    data_source = st.radio(
        "Choose how to load data:",
        ["Use Default Dataset (Telangana)", "Upload Custom Dataset"],
        horizontal=True
    )
    
    if data_source == "Use Default Dataset (Telangana)":
        if st.button("Load Default Dataset", type="primary"):
            with st.spinner("Loading default dataset..."):
                df, error = load_default_data()
                if df is not None:
                    st.success(f"✅ Successfully loaded default dataset with {df.shape[0]} rows and {df.shape[1]} columns!")
                else:
                    st.error(error)
    
    else:
        uploaded_file = st.file_uploader(
            "Upload your dataset (CSV or Excel)",
            type=['csv', 'xlsx'],
            help="Upload a CSV or Excel file with agricultural data"
        )
        
        if uploaded_file is not None:
            try:
                with st.spinner("Loading uploaded dataset..."):
                    processor = st.session_state.processor
                    
                    if uploaded_file.name.endswith('.csv'):
                        df = pd.read_csv(uploaded_file)
                    else:
                        df = pd.read_excel(uploaded_file)
                    
                    st.session_state.df_original = df
                    st.session_state.data_loaded = True
                    st.success(f"✅ Successfully loaded {uploaded_file.name} with {df.shape[0]} rows and {df.shape[1]} columns!")
            except Exception as e:
                st.error(f"Error loading file: {str(e)}")
    
    # Display data if loaded
    if st.session_state.data_loaded and st.session_state.df_original is not None:
        df = st.session_state.df_original
        
        st.markdown("---")
        st.markdown('<h2 class="sub-header">Dataset Overview</h2>', unsafe_allow_html=True)
        
        # Basic statistics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Rows", f"{df.shape[0]:,}")
        with col2:
            st.metric("Total Columns", df.shape[1])
        with col3:
            st.metric("Numeric Columns", len(df.select_dtypes(include=[np.number]).columns))
        with col4:
            st.metric("Missing Values", df.isnull().sum().sum())
        
        # Data preview
        st.markdown('<h2 class="sub-header">Data Preview</h2>', unsafe_allow_html=True)
        
        preview_rows = st.slider("Number of rows to display", 5, 50, 10)
        st.dataframe(df.head(preview_rows), use_container_width=True)
        
        # Column information
        st.markdown('<h2 class="sub-header">Column Information</h2>', unsafe_allow_html=True)
        
        col_info = pd.DataFrame({
            'Column Name': df.columns,
            'Data Type': df.dtypes.astype(str),
            'Non-Null Count': df.count().values,
            'Null Count': df.isnull().sum().values,
            'Unique Values': [df[col].nunique() for col in df.columns]
        })
        st.dataframe(col_info, use_container_width=True)
        
        # Summary statistics
        st.markdown('<h2 class="sub-header">Summary Statistics</h2>', unsafe_allow_html=True)
        
        stat_type = st.radio("Select statistics type:", ["Numerical Features", "Categorical Features"], horizontal=True)
        
        if stat_type == "Numerical Features":
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                st.dataframe(df[numeric_cols].describe(), use_container_width=True)
            else:
                st.info("No numerical columns found in the dataset.")
        else:
            cat_cols = df.select_dtypes(include=['object']).columns
            if len(cat_cols) > 0:
                st.write("**Value Counts for Categorical Features:**")
                selected_cat = st.selectbox("Select categorical column:", cat_cols)
                value_counts = df[selected_cat].value_counts().reset_index()
                value_counts.columns = [selected_cat, 'Count']
                st.dataframe(value_counts, use_container_width=True)
            else:
                st.info("No categorical columns found in the dataset.")
        
        # Data preprocessing
        st.markdown("---")
        st.markdown('<h2 class="sub-header">Data Preprocessing</h2>', unsafe_allow_html=True)
        
        if st.button("Preprocess Data", type="primary"):
            with st.spinner("Preprocessing data... This may take a moment."):
                try:
                    processor = st.session_state.processor
                    df_processed, outlier_stats = processor.preprocess_full_pipeline(df.copy(), fit=True)
                    st.session_state.df_processed = df_processed
                    
                    st.success("✅ Data preprocessing completed successfully!")
                    
                    # Show outlier statistics
                    st.markdown("### Outlier Treatment Summary")
                    outlier_df = pd.DataFrame({
                        'Feature': list(outlier_stats.keys()),
                        'Outliers Detected': list(outlier_stats.values())
                    })
                    st.dataframe(outlier_df, use_container_width=True)
                    
                    # Show processed data preview
                    st.markdown("### Processed Data Preview")
                    st.dataframe(df_processed.head(10), use_container_width=True)
                    
                except Exception as e:
                    st.error(f"Error during preprocessing: {str(e)}")
    
    else:
        st.info("👆 Please load a dataset to continue.")

# ============================================================================
# PAGE 3: EDA DASHBOARD
# ============================================================================
elif page == "📈 EDA Dashboard":
    st.markdown('<h1 class="main-header">📈 Exploratory Data Analysis</h1>', unsafe_allow_html=True)
    
    if not st.session_state.data_loaded:
        st.warning("⚠️ Please load data from the 'Data Upload & Preview' page first.")
    else:
        df = st.session_state.df_original
        visualizer = st.session_state.visualizer
        
        # Generate EDA plots button
        if st.button("Generate All EDA Plots", type="primary"):
            with st.spinner("Generating comprehensive EDA visualizations... This may take a minute."):
                try:
                    plots = visualizer.generate_all_eda_plots(df)
                    st.success(f"✅ Generated {sum(len(v) for v in plots.values())} EDA plots successfully!")
                except Exception as e:
                    st.error(f"Error generating plots: {str(e)}")
        
        st.markdown("---")
        
        # Tabs for different analyses
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📊 Correlation Analysis",
            "📈 Distributions",
            "📦 Outlier Detection",
            "🔗 Scatter Matrix",
            "📋 Categorical Analysis"
        ])
        
        with tab1:
            st.markdown("### Correlation Heatmap")
            st.write("This heatmap shows the correlation between all numerical features in the dataset.")
            
            heatmap_path = 'eda_plots/correlation_heatmap.png'
            if not display_image_if_exists(heatmap_path, "Correlation Heatmap"):
                st.info("Click 'Generate All EDA Plots' to create visualizations.")
                
                # Alternative: Show correlation matrix as table
                if st.checkbox("Show correlation matrix as table"):
                    numeric_df = df.select_dtypes(include=[np.number])
                    st.dataframe(numeric_df.corr().style.background_gradient(cmap='coolwarm', axis=None), 
                               use_container_width=True)
        
        with tab2:
            st.markdown("### Feature Distributions")
            st.write("These histograms show the distribution of key numerical features.")
            
            # Select feature to display
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            selected_feature = st.selectbox("Select feature to view distribution:", numeric_cols)
            
            dist_path = f'eda_plots/dist_{selected_feature}.png'
            if not display_image_if_exists(dist_path, f"Distribution of {selected_feature}"):
                st.info("Click 'Generate All EDA Plots' to create visualizations.")
        
        with tab3:
            st.markdown("### Boxplots for Outlier Detection")
            st.write("Boxplots help identify outliers in the data.")
            
            selected_feature_box = st.selectbox("Select feature for boxplot:", numeric_cols, key='boxplot_select')
            
            box_path = f'eda_plots/boxplot_{selected_feature_box}.png'
            if not display_image_if_exists(box_path, f"Boxplot for {selected_feature_box}"):
                st.info("Click 'Generate All EDA Plots' to create visualizations.")
        
        with tab4:
            st.markdown("### Scatter Matrix (Core Variables)")
            st.write("This matrix shows relationships between key variables through scatter plots.")
            
            scatter_path = 'eda_plots/scatter_matrix.png'
            if not display_image_if_exists(scatter_path, "Scatter Matrix"):
                st.info("Click 'Generate All EDA Plots' to create visualizations.")
        
        with tab5:
            st.markdown("### Categorical Analysis")
            st.write("Analysis of crop yield by categorical variables.")
            
            cat_cols = ['Season', 'District', 'Crop']
            available_cats = [col for col in cat_cols if col in df.columns]
            
            if available_cats:
                selected_cat = st.selectbox("Select categorical variable:", available_cats)
                cat_path = f'eda_plots/yield_by_{selected_cat.lower()}.png'
                
                if not display_image_if_exists(cat_path, f"Yield by {selected_cat}"):
                    st.info("Click 'Generate All EDA Plots' to create visualizations.")
            else:
                st.warning("No categorical columns found for analysis.")
        
        # Additional insights
        st.markdown("---")
        st.markdown('<h2 class="sub-header">📊 Key Insights</h2>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            if 'Yield' in df.columns:
                st.markdown("#### Yield Statistics")
                st.write(f"- **Mean Yield**: {df['Yield'].mean():.2f}")
                st.write(f"- **Median Yield**: {df['Yield'].median():.2f}")
                st.write(f"- **Std Deviation**: {df['Yield'].std():.2f}")
                st.write(f"- **Min Yield**: {df['Yield'].min():.2f}")
                st.write(f"- **Max Yield**: {df['Yield'].max():.2f}")
        
        with col2:
            if 'Crop' in df.columns:
                st.markdown("#### Dataset Composition")
                st.write(f"- **Total Records**: {len(df):,}")
                st.write(f"- **Unique Crops**: {df['Crop'].nunique()}")
                if 'District' in df.columns:
                    st.write(f"- **Unique Districts**: {df['District'].nunique()}")
                if 'Season' in df.columns:
                    st.write(f"- **Seasons**: {df['Season'].nunique()}")

# ============================================================================
# PAGE 4: MODEL TRAINING
# ============================================================================
elif page == "🤖 Model Training":
    st.markdown('<h1 class="main-header">🤖 Model Training & Evaluation</h1>', unsafe_allow_html=True)
    
    if not st.session_state.data_loaded:
        st.warning("⚠️ Please load and preprocess data first.")
    else:
        # Use processed data if available, otherwise process now
        if st.session_state.df_processed is None:
            st.info("Data hasn't been preprocessed yet. Preprocessing now...")
            with st.spinner("Preprocessing data..."):
                try:
                    processor = st.session_state.processor
                    df_processed, _ = processor.preprocess_full_pipeline(
                        st.session_state.df_original.copy(), 
                        fit=True
                    )
                    st.session_state.df_processed = df_processed
                except Exception as e:
                    st.error(f"Error preprocessing data: {str(e)}")
                    st.stop()
        
        df = st.session_state.df_processed
        
        # Training configuration
        st.markdown('<h2 class="sub-header">Training Configuration</h2>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            test_size = st.slider("Test Set Size (%)", 10, 40, 20) / 100
            random_state = st.number_input("Random Seed", 0, 100, 42)
        
        with col2:
            st.markdown("#### Select Models to Train:")
            train_rf = st.checkbox("Random Forest", value=True)
            train_xgb = st.checkbox("XGBoost", value=True)
            train_gb = st.checkbox("Gradient Boosting", value=True)
        
        # Train models button
        if st.button("Train Models", type="primary"):
            if not any([train_rf, train_xgb, train_gb]):
                st.error("Please select at least one model to train.")
            else:
                with st.spinner("Training models... This may take a few minutes."):
                    try:
                        trainer = ModelTrainer()
                        
                        # Prepare data
                        X_train, X_test, y_train, y_test = trainer.prepare_data(
                            df, 
                            target_col='Yield',
                            test_size=test_size,
                            random_state=random_state
                        )
                        
                        st.info(f"Training set: {X_train.shape[0]} samples | Test set: {X_test.shape[0]} samples")
                        
                        results = {}
                        
                        # Train selected models
                        progress_bar = st.progress(0)
                        models_to_train = []
                        if train_rf: models_to_train.append('RandomForest')
                        if train_xgb: models_to_train.append('XGBoost')
                        if train_gb: models_to_train.append('GradientBoosting')
                        
                        for idx, model_name in enumerate(models_to_train):
                            st.write(f"Training {model_name}...")
                            
                            if model_name == 'RandomForest':
                                model = trainer.train_random_forest(X_train, y_train)
                            elif model_name == 'XGBoost':
                                model = trainer.train_xgboost(X_train, y_train)
                            elif model_name == 'GradientBoosting':
                                model = trainer.train_gradient_boosting(X_train, y_train)
                            
                            results[model_name] = trainer.evaluate_model(model, X_test, y_test, model_name)
                            progress_bar.progress((idx + 1) / len(models_to_train))
                        
                        st.session_state.trainer = trainer
                        st.session_state.models_trained = True
                        st.session_state.X_test = X_test
                        st.session_state.y_test = y_test
                        
                        st.success(f"✅ Successfully trained {len(models_to_train)} models!")
                        
                        # Save best model
                        best_name, best_model, best_metrics = trainer.get_best_model()
                        model_path = f'models/{best_name.lower()}_model.pkl'
                        trainer.save_model(best_model, model_path)
                        st.info(f"💾 Best model ({best_name}) saved to {model_path}")
                        
                    except Exception as e:
                        st.error(f"Error during training: {str(e)}")
                        import traceback
                        st.code(traceback.format_exc())
        
        # Display results if models are trained
        if st.session_state.models_trained and st.session_state.trainer:
            st.markdown("---")
            st.markdown('<h2 class="sub-header">Model Performance</h2>', unsafe_allow_html=True)
            
            trainer = st.session_state.trainer
            results = trainer.results
            
            # Performance comparison table
            st.markdown("### Performance Metrics Comparison")
            
            metrics_df = pd.DataFrame({
                'Model': list(results.keys()),
                'MAE': [results[m]['MAE'] for m in results.keys()],
                'RMSE': [results[m]['RMSE'] for m in results.keys()],
                'R² Score': [results[m]['R2'] for m in results.keys()]
            })
            metrics_df = metrics_df.sort_values('R² Score', ascending=False)
            
            st.dataframe(
                metrics_df.style.highlight_max(subset=['R² Score'], color='lightgreen')
                         .highlight_min(subset=['MAE', 'RMSE'], color='lightgreen'),
                use_container_width=True
            )
            
            # Best model highlight
            best_name, best_model, best_metrics = trainer.get_best_model()
            st.success(f"🏆 Best Model: **{best_name}** with R² Score of **{best_metrics['R2']:.4f}**")
            
            # Visualizations
            st.markdown("---")
            st.markdown("### Performance Visualizations")
            
            # Generate and display model comparison plot
            visualizer = st.session_state.visualizer
            comp_path = visualizer.plot_model_comparison(results)
            display_image_if_exists(comp_path, "Model Performance Comparison")
            
            # Feature importance
            st.markdown("---")
            st.markdown("### Feature Importance Analysis")
            
            selected_model = st.selectbox("Select model for feature importance:", list(results.keys()))
            
            importance_df = trainer.get_feature_importance_df(selected_model, top_n=15)
            if importance_df is not None:
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    # Plot feature importance
                    imp_path = visualizer.plot_feature_importance(importance_df, selected_model)
                    display_image_if_exists(imp_path, f"Feature Importance - {selected_model}")
                
                with col2:
                    st.markdown("#### Top 10 Features")
                    st.dataframe(importance_df.head(10), use_container_width=True)
            
            # Actual vs Predicted
            st.markdown("---")
            st.markdown("### Actual vs Predicted Values")
            
            selected_model_pred = st.selectbox("Select model for prediction plot:", 
                                              list(results.keys()), key='pred_select')
            
            y_test = st.session_state.y_test
            y_pred = results[selected_model_pred]['predictions']
            
            pred_path = visualizer.plot_actual_vs_predicted(y_test, y_pred, selected_model_pred)
            display_image_if_exists(pred_path, f"Actual vs Predicted - {selected_model_pred}")

# ============================================================================
# PAGE 5: SINGLE PREDICTION
# ============================================================================
elif page == "🎯 Single Prediction":
    st.markdown('<h1 class="main-header">🎯 Single Record Prediction</h1>', unsafe_allow_html=True)
    
    if not st.session_state.models_trained:
        st.warning("⚠️ Please train models first from the 'Model Training' page.")
    else:
        trainer = st.session_state.trainer
        processor = st.session_state.processor
        
        # Model selection
        available_models = list(trainer.models.keys())
        selected_model = st.selectbox("Select Model for Prediction:", available_models)
        
        model = trainer.models[selected_model]
        
        st.markdown('<h2 class="sub-header">Enter Crop and Weather Parameters</h2>', unsafe_allow_html=True)
        
        # Get feature names from processed data
        df_processed = st.session_state.df_processed
        feature_cols = [col for col in df_processed.columns if col != 'Yield']
        
        # Create input form
        with st.form("single_prediction_form"):
            input_data = {}
            
            # Organize inputs in columns
            col1, col2, col3 = st.columns(3)
            
            for idx, col in enumerate(feature_cols):
                target_col = col1 if idx % 3 == 0 else (col2 if idx % 3 == 1 else col3)
                
                with target_col:
                    # Get sample value from data
                    sample_value = df_processed[col].iloc[0]
                    
                    if df_processed[col].dtype in ['int64', 'float64']:
                        min_val = float(df_processed[col].min())
                        max_val = float(df_processed[col].max())
                        mean_val = float(df_processed[col].mean())
                        
                        input_data[col] = st.number_input(
                            col,
                            min_value=min_val,
                            max_value=max_val,
                            value=mean_val,
                            help=f"Range: {min_val:.2f} to {max_val:.2f}"
                        )
                    else:
                        unique_vals = df_processed[col].unique().tolist()
                        input_data[col] = st.selectbox(col, unique_vals)
            
            submitted = st.form_submit_button("Predict Yield", type="primary")
            
            if submitted:
                try:
                    # Create DataFrame with input data
                    input_df = pd.DataFrame([input_data])
                    
                    # Make prediction
                    prediction = trainer.predict(model, input_df)[0]
                    
                    # Display result
                    st.markdown("---")
                    st.markdown('<h2 class="sub-header">Prediction Result</h2>', unsafe_allow_html=True)
                    
                    col1, col2, col3 = st.columns([1, 2, 1])
                    with col2:
                        st.markdown(f"""
                        <div style="background-color: #E8F5E9; padding: 2rem; border-radius: 1rem; 
                                    text-align: center; border: 2px solid #4CAF50;">
                            <h2 style="color: #2E7D32; margin: 0;">Predicted Crop Yield</h2>
                            <h1 style="color: #1B5E20; margin: 1rem 0; font-size: 3rem;">{prediction:.2f}</h1>
                            <p style="color: #558B2F; font-size: 1.2rem; margin: 0;">kg/hectare</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    # Show input summary
                    st.markdown("### Input Summary")
                    input_summary = pd.DataFrame({
                        'Parameter': list(input_data.keys()),
                        'Value': list(input_data.values())
                    })
                    st.dataframe(input_summary, use_container_width=True)
                    
                except Exception as e:
                    st.error(f"Error making prediction: {str(e)}")

# ============================================================================
# PAGE 6: BATCH PREDICTION
# ============================================================================
elif page == "📦 Batch Prediction":
    st.markdown('<h1 class="main-header">📦 Batch Prediction</h1>', unsafe_allow_html=True)
    
    if not st.session_state.models_trained:
        st.warning("⚠️ Please train models first from the 'Model Training' page.")
    else:
        trainer = st.session_state.trainer
        processor = st.session_state.processor
        
        # Model selection
        available_models = list(trainer.models.keys())
        selected_model = st.selectbox("Select Model for Batch Prediction:", available_models)
        
        model = trainer.models[selected_model]
        
        st.markdown('<h2 class="sub-header">Upload Data for Batch Prediction</h2>', unsafe_allow_html=True)
        
        st.info("""
        📋 **Instructions:**
        1. Upload a CSV or Excel file with the same columns as the training data
        2. The file should NOT include the 'Yield' column
        3. Make sure all required features are present and properly formatted
        """)
        
        uploaded_file = st.file_uploader(
            "Upload CSV or Excel file",
            type=['csv', 'xlsx'],
            help="Upload file with data for batch prediction"
        )
        
        if uploaded_file is not None:
            try:
                # Load data
                if uploaded_file.name.endswith('.csv'):
                    batch_df = pd.read_csv(uploaded_file)
                else:
                    batch_df = pd.read_excel(uploaded_file)
                
                st.success(f"✅ Loaded {len(batch_df)} records from {uploaded_file.name}")
                
                # Show preview
                st.markdown("### Data Preview")
                st.dataframe(batch_df.head(10), use_container_width=True)
                
                # Preprocess and predict
                if st.button("Generate Predictions", type="primary"):
                    with st.spinner("Processing data and generating predictions..."):
                        try:
                            # Preprocess the batch data
                            batch_processed, _ = processor.preprocess_full_pipeline(
                                batch_df.copy(),
                                target_col='Yield',
                                fit=False  # Use existing encoders and scalers
                            )
                            
                            # Remove yield column if present
                            if 'Yield' in batch_processed.columns:
                                X_batch = batch_processed.drop(columns=['Yield'])
                            else:
                                X_batch = batch_processed
                            
                            # Make predictions
                            predictions = trainer.predict(model, X_batch)
                            
                            # Add predictions to original dataframe
                            result_df = batch_df.copy()
                            result_df['Predicted_Yield'] = predictions
                            
                            st.success(f"✅ Generated predictions for {len(result_df)} records!")
                            
                            # Display results
                            st.markdown("---")
                            st.markdown("### Prediction Results")
                            
                            # Summary statistics
                            col1, col2, col3, col4 = st.columns(4)
                            with col1:
                                st.metric("Total Predictions", len(predictions))
                            with col2:
                                st.metric("Mean Predicted Yield", f"{predictions.mean():.2f}")
                            with col3:
                                st.metric("Min Predicted Yield", f"{predictions.min():.2f}")
                            with col4:
                                st.metric("Max Predicted Yield", f"{predictions.max():.2f}")
                            
                            # Show results table
                            st.dataframe(result_df, use_container_width=True)
                            
                            # Download button
                            csv = result_df.to_csv(index=False).encode('utf-8')
                            st.download_button(
                                label="📥 Download Predictions as CSV",
                                data=csv,
                                file_name=f'batch_predictions_{selected_model.lower()}.csv',
                                mime='text/csv',
                                type="primary"
                            )
                            
                        except Exception as e:
                            st.error(f"Error during batch prediction: {str(e)}")
                            import traceback
                            st.code(traceback.format_exc())
                
            except Exception as e:
                st.error(f"Error loading file: {str(e)}")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 2rem;">
    <p>🌾 Crop Yield Prediction System | Built with Streamlit & Scikit-learn</p>
    <p>For best results, ensure your data is clean and properly formatted</p>
</div>
""", unsafe_allow_html=True)
