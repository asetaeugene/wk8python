import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import nltk
from nltk.corpus import stopwords

# --- Page Configuration ---
st.set_page_config(layout="wide", page_title="CORD-19 Data Explorer")

# --- Data Loading and Caching ---
# Use st.cache_data to load and clean the data only once, which improves performance.
@st.cache_data
def load_and_clean_data():
    """
    Loads the CORD-19 metadata, cleans it, and prepares it for analysis.
    Returns: A cleaned pandas DataFrame.
    """
    try:
        # Load the dataset. low_memory=False is used to prevent dtype errors with mixed types.
        df = pd.read_csv('metadata.csv', low_memory=False)
    except FileNotFoundError:
        # Display an error if the file is not found and stop the app.
        st.error("Error: metadata.csv not found. Please make sure the file is in the same folder as app.py.")
        return None

    # --- Data Cleaning Steps ---
    # Select only the columns we need to reduce memory usage.
    columns_to_keep = ['title', 'journal', 'abstract', 'authors', 'publish_time', 'source_x']
    df = df[columns_to_keep]

    # Drop rows where essential information is missing.
    df.dropna(subset=['abstract', 'publish_time', 'journal', 'title'], inplace=True)
    
    # Convert 'publish_time' to datetime objects. 'coerce' will turn unparseable dates into NaT.
    df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
    
    # Drop rows that failed the datetime conversion.
    df.dropna(subset=['publish_time'], inplace=True)
    
    # Extract the year and convert it to an integer for the slider.
    df['year'] = df['publish_time'].dt.year
    df['year'] = df['year'].astype(int)
    
    return df

# Load the data using the cached function.
df = load_and_clean_data()

# --- Main Application Logic ---
# This part only runs if the data was loaded successfully.
if df is not None:

    # --- Stopwords Setup for Word Cloud ---
    # We do this once to be efficient.
    try:
        stop_words = set(stopwords.words('english'))
    except LookupError:
        # Download stopwords if not already present on the system.
        st.info("Downloading NLP stopwords. This will only happen once.")
        nltk.download('stopwords')
        stop_words = set(stopwords.words('english'))
    
    # Add domain-specific words to the stopword list to improve word cloud quality.
    stop_words.update(['et', 'al', 'covid-19', 'sars-cov-2', 'coronavirus', '2019', '2020', '2021', '2022'])

    # --- App Title and Description ---
    st.title("COVID-19 Research Paper Explorer 📄")
    st.markdown("""
    This application provides an interactive exploration of the CORD-19 dataset, which contains research papers related to COVID-19 and other coronaviruses.
    
    **Use the filters in the sidebar on the left to analyze the data within a specific year range.**
    """)

    # --- Sidebar for Filters ---
    st.sidebar.header("Filter Your Data")
    
    # Get the min and max year from the data for the slider range.
    min_year, max_year = int(df['year'].min()), int(df['year'].max())
    
    # Create a slider widget in the sidebar.
    selected_year_range = st.sidebar.slider(
        "Select Publication Year Range",
        min_value=min_year,
        max_value=max_year,
        value=(2019, max_year) # Set a default range.
    )
    
    # Filter the dataframe based on the user's selection from the slider.
    filtered_df = df[(df['year'] >= selected_year_range[0]) & (df['year'] <= selected_year_range[1])]

    # --- Main Page Layout ---
    st.header(f"Analysis for Years: {selected_year_range[0]} - {selected_year_range[1]}")
    st.metric("Total Papers in Selection", f"{filtered_df.shape[0]:,}")

    # Create two columns for the visualizations.
    col1, col2 = st.columns(2)

    with col1:
        # --- Visualization 1: Publications over Time ---
        st.subheader("Publications Over Time")
        papers_by_year = filtered_df['year'].value_counts().sort_index()
        fig1, ax1 = plt.subplots()
        sns.barplot(x=papers_by_year.index, y=papers_by_year.values, ax=ax1, color='skyblue')
        ax1.set_title("Number of Publications per Year")
        ax1.set_xlabel("Year")
        ax1.set_ylabel("Number of Papers")
        st.pyplot(fig1)

        # --- Visualization 2: Top Journals ---
        st.subheader("Top Publishing Journals")
        top_journals = filtered_df['journal'].value_counts().nlargest(10)
        fig2, ax2 = plt.subplots()
        sns.barplot(x=top_journals.values, y=top_journals.index, ax=ax2, palette='viridis')
        ax2.set_title("Top 10 Journals")
        ax2.set_xlabel("Number of Papers")
        ax2.set_ylabel("") # Hide the y-axis label
        st.pyplot(fig2)

    with col2:
        # --- Visualization 3: Word Cloud of Titles ---
        st.subheader("Most Frequent Words in Paper Titles")
        if not filtered_df.empty:
            # Combine all titles into a single block of text.
            all_titles = ' '.join(filtered_df['title'].astype(str).str.lower())
            
            # Generate the word cloud.
            wordcloud = WordCloud(
                stopwords=stop_words,
                background_color='white',
                width=800,
                height=550, # Adjusted height for better fit
                colormap='plasma'
            ).generate(all_titles)
            
            fig3, ax3 = plt.subplots(figsize=(10, 6)) # Adjust figure size for clarity
            ax3.imshow(wordcloud, interpolation='bilinear')
            ax3.axis('off') # Hide the plot axes
            st.pyplot(fig3)
        else:
            st.write("No data available to generate a word cloud for this year range.")

    # --- Data Sample Display ---
    st.subheader("Data Sample")
    st.write("Below is a random sample of 10 papers from your selection.")
    
    # Display a sample of the filtered data in a clean table.
    st.dataframe(filtered_df[['title', 'authors', 'journal', 'year']].sample(min(10, len(filtered_df))))