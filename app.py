import streamlit as st
import pandas as pd
import numpy as np
import re
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
import pickle
import os

# Set page config
st.set_page_config(
    page_title="AI Poetry Generator",
    page_icon="📜",
    layout="wide"
)

# Title and description
st.title("📜 AI Poetry Generator with LSTM")
st.markdown("""
This application uses an LSTM neural network to generate creative poetry based on seed phrases.
Train the model on poetry data and then generate your own verses!
""")

# Initialize session state
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False
if 'model' not in st.session_state:
    st.session_state.model = None
if 'tokenizer' not in st.session_state:
    st.session_state.tokenizer = None
if 'seq_length' not in st.session_state:
    st.session_state.seq_length = 5
if 'vocabulary_size' not in st.session_state:
    st.session_state.vocabulary_size = 0
if 'index_word' not in st.session_state:
    st.session_state.index_word = {}

# Sidebar for configuration
st.sidebar.header("⚙️ Configuration")

# Create tabs
tab1, tab2, tab3 = st.tabs(["📊 Data Preparation", "🧠 Model Training", "✨ Generate Poetry"])

with tab1:
    st.header("Data Preparation")
    
    # File upload
    uploaded_file = st.file_uploader("Upload Poetry Dataset (CSV)", type=['csv'])
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        
        st.success(f"✅ Dataset loaded successfully!")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Number of Poems", df.shape[0])
        with col2:
            st.metric("Number of Columns", df.shape[1])
        
        st.subheader("Dataset Preview")
        st.dataframe(df.head(), use_container_width=True)
        
        st.subheader("Dataset Info")
        st.write("Columns:", df.columns.tolist())
        st.write("Missing Values:")
        st.write(df.isnull().sum())
        
        # Preprocess the data
        if st.button("🔄 Preprocess Data"):
            with st.spinner("Processing text corpus..."):
                # Concatenate poems
                poems = df['Poem'].dropna().tolist()
                text_corpus = '\n'.join(poems)
                
                # Clean text
                text_corpus_lower = text_corpus.lower()
                text_corpus_no_cr = text_corpus_lower.replace('\r', '')
                text_corpus_cleaned = re.sub(r'\n+', ' ', text_corpus_no_cr)
                text_corpus_cleaned = re.sub(r'[^a-z0-9\s]', '', text_corpus_cleaned)
                text_corpus_cleaned = re.sub(r' +', ' ', text_corpus_cleaned)
                text_corpus_cleaned = text_corpus_cleaned.strip()
                
                st.session_state.text_corpus_cleaned = text_corpus_cleaned
                
                st.success("✅ Text preprocessing complete!")
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Total Characters", len(text_corpus_cleaned))
                with col2:
                    st.metric("Total Words (approx)", len(text_corpus_cleaned.split()))
                
                st.subheader("Sample of Cleaned Text")
                st.text(text_corpus_cleaned[:500])

with tab2:
    st.header("Model Training")
    
    if 'text_corpus_cleaned' not in st.session_state:
        st.warning("⚠️ Please load and preprocess data first in the 'Data Preparation' tab.")
    else:
        # Model hyperparameters
        st.subheader("Model Hyperparameters")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            seq_length = st.slider("Sequence Length", 3, 10, 5)
            st.session_state.seq_length = seq_length
        with col2:
            lstm_units = st.slider("LSTM Units", 64, 256, 128, step=32)
        with col3:
            dropout_rate = st.slider("Dropout Rate", 0.1, 0.5, 0.3, step=0.1)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            embedding_dim = st.slider("Embedding Dimension", 50, 200, 100, step=25)
        with col2:
            num_lstm_layers = st.selectbox("Number of LSTM Layers", [1, 2], index=1)
        with col3:
            epochs = st.slider("Training Epochs", 5, 30, 15)
        
        subset_size = st.slider("Training Data Subset Size", 10000, 200000, 100000, step=10000)
        
        if st.button("🚀 Train Model"):
            with st.spinner("Training model... This may take a while."):
                try:
                    # Tokenize
                    tokenizer = Tokenizer(num_words=None, oov_token="<unk>")
                    tokenizer.fit_on_texts([st.session_state.text_corpus_cleaned])
                    word_sequences = tokenizer.texts_to_sequences([st.session_state.text_corpus_cleaned])
                    word_sequence = word_sequences[0]
                    
                    word_index = tokenizer.word_index
                    vocabulary_size = len(word_index)
                    
                    st.session_state.tokenizer = tokenizer
                    st.session_state.vocabulary_size = vocabulary_size
                    st.session_state.index_word = {index: word for word, index in word_index.items()}
                    
                    # Create sequences
                    input_sequences = []
                    target_words = []
                    
                    for i in range(len(word_sequence) - seq_length):
                        seq_in = word_sequence[i : i + seq_length]
                        input_sequences.append(seq_in)
                        seq_out = word_sequence[i + seq_length]
                        target_words.append(seq_out)
                    
                    padded_sequences = pad_sequences(input_sequences, maxlen=seq_length, padding='pre')
                    target_words = np.array(target_words)
                    
                    # Create subset
                    actual_subset_size = min(subset_size, len(padded_sequences))
                    padded_sequences_subset = padded_sequences[:actual_subset_size]
                    target_words_subset = target_words[:actual_subset_size]
                    
                    # Build model
                    model = Sequential()
                    model.add(Embedding(input_dim=vocabulary_size + 1, output_dim=embedding_dim))
                    
                    if num_lstm_layers == 2:
                        model.add(LSTM(lstm_units, return_sequences=True))
                        model.add(LSTM(lstm_units))
                    else:
                        model.add(LSTM(lstm_units))
                    
                    model.add(Dropout(dropout_rate))
                    model.add(Dense(vocabulary_size + 1, activation='softmax'))
                    
                    model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
                    
                    # Training progress
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    # Train model
                    history = model.fit(
                        padded_sequences_subset,
                        target_words_subset,
                        epochs=epochs,
                        batch_size=64,
                        verbose=0
                    )
                    
                    st.session_state.model = model
                    st.session_state.model_trained = True
                    
                    progress_bar.progress(100)
                    status_text.text("Training complete!")
                    
                    st.success("✅ Model trained successfully!")
                    
                    # Display training metrics
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Final Loss", f"{history.history['loss'][-1]:.4f}")
                    with col2:
                        st.metric("Final Accuracy", f"{history.history['accuracy'][-1]:.4f}")
                    
                    # Plot training history
                    st.subheader("Training History")
                    chart_data = pd.DataFrame({
                        'Loss': history.history['loss'],
                        'Accuracy': history.history['accuracy']
                    })
                    st.line_chart(chart_data)
                    
                except Exception as e:
                    st.error(f"❌ Error during training: {str(e)}")

with tab3:
    st.header("Generate Poetry")
    
    if not st.session_state.model_trained:
        st.warning("⚠️ Please train the model first in the 'Model Training' tab.")
    else:
        st.success("✅ Model is ready to generate poetry!")
        
        # Function to generate text
        def generate_text(model, tokenizer, seq_length, seed_text, num_words_to_generate, index_word):
            generated_text = seed_text.lower()
            current_sequence = seed_text.lower().split()
            
            for _ in range(num_words_to_generate):
                token_list = tokenizer.texts_to_sequences([current_sequence])[0]
                token_list = pad_sequences([token_list], maxlen=seq_length, padding='pre')
                predicted_probabilities = model.predict(token_list, verbose=0)[0]
                predicted_word_index = np.argmax(predicted_probabilities)
                output_word = index_word.get(predicted_word_index, "<unk>")
                generated_text += " " + output_word
                current_sequence.append(output_word)
                
                if len(current_sequence) > seq_length:
                    current_sequence = current_sequence[1:]
            
            return generated_text
        
        # Input section
        st.subheader("Enter Your Seed Phrase")
        seed_text = st.text_input("Seed phrase (3-5 words recommended)", "the wind blows")
        num_words = st.slider("Number of words to generate", 10, 50, 20)
        
        col1, col2 = st.columns([1, 4])
        with col1:
            generate_button = st.button("✨ Generate Poetry", type="primary")
        
        if generate_button:
            if seed_text.strip():
                with st.spinner("Generating poetry..."):
                    generated_poetry = generate_text(
                        st.session_state.model,
                        st.session_state.tokenizer,
                        st.session_state.seq_length,
                        seed_text,
                        num_words,
                        st.session_state.index_word
                    )
                    
                    st.subheader("Generated Poetry")
                    st.markdown(f"**Seed:** *{seed_text}*")
                    st.info(generated_poetry)
            else:
                st.warning("Please enter a seed phrase.")
        
        # Pre-defined examples
        st.subheader("Try These Examples")
        example_seeds = [
            "the sky is blue",
            "flowers bloom softly",
            "a lonely star",
            "love is a flower",
            "a silent night"
        ]
        
        cols = st.columns(len(example_seeds))
        for i, seed in enumerate(example_seeds):
            with cols[i]:
                if st.button(f"'{seed}'", key=f"example_{i}"):
                    with st.spinner("Generating..."):
                        generated = generate_text(
                            st.session_state.model,
                            st.session_state.tokenizer,
                            st.session_state.seq_length,
                            seed,
                            20,
                            st.session_state.index_word
                        )
                        st.info(generated)

# Sidebar info
st.sidebar.markdown("---")
st.sidebar.subheader("About")
st.sidebar.info("""
This app implements an LSTM-based text generation model for creating poetry.

**Features:**
- Data preprocessing
- LSTM model training
- Creative text generation
- Adjustable hyperparameters

**Model Architecture:**
- Embedding Layer
- LSTM Layer(s)
- Dropout Layer
- Dense Output Layer
""")

st.sidebar.markdown("---")
st.sidebar.caption("Built with Streamlit & TensorFlow")
