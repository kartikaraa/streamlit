import streamlit as st
import numpy as np
import pickle
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, LSTM, Embedding, Dropout, Attention, Concatenate, Lambda
import os

# =================================================================================
# 1. KONFIGURASI
# =================================================================================
st.set_page_config(
    page_title="Image Captioning AI",
    page_icon="🐕",
    layout="wide"
)

MAX_LENGTH = 35 
IMG_SIZE = (224, 224)
D_MODEL = 256

# =================================================================================
# 2. DEFINISI ARSITEKTUR MODEL 
# =================================================================================
def build_model(vocab_size, max_length):
    # Input 1: Gambar Spasial 
    inputs1 = Input(shape=(49, 2048), name='image_input') 
    fe1 = Dropout(0.5)(inputs1)
    fe2 = Dense(D_MODEL, activation='relu')(fe1) 
    
    # Input 2: Sequence Teks 
    inputs2 = Input(shape=(max_length,), name='text_input')
    se1 = Embedding(vocab_size, D_MODEL, mask_zero=True)(inputs2)
    se2 = Dropout(0.5)(se1)
    
    # LSTM
    se3, state_h, state_c = LSTM(D_MODEL, return_sequences=False, return_state=True)(se2)
    
    # ATTENTION MECHANISM
    # 1. Expand dimensi LSTM state
    se3_expanded = Lambda(lambda x: tf.expand_dims(x, axis=1), name='expand_lstm')(se3)
    
    # 2. Attention Layer
    context = Attention(name='attention')([se3_expanded, fe2])
    
    # 3. Squeeze context
    context = Lambda(lambda x: tf.squeeze(x, axis=1), name='squeeze_context')(context)
    
    # 4. Decoder
    decoder1 = Concatenate(name='concat')([se3, context]) 
    decoder2 = Dense(D_MODEL, activation='relu')(decoder1)
    decoder2 = Dropout(0.5)(decoder2) 
    outputs = Dense(vocab_size, activation='softmax')(decoder2)
    
    # Buat Model
    model = Model(inputs=[inputs1, inputs2], outputs=outputs)
    return model

# =================================================================================
# 3. LOAD RESOURCES
# =================================================================================
@st.cache_resource
def load_resources():
    try:
        # A. Load Tokenizer
        with open('tokenizer.pkl', 'rb') as f:
            tokenizer = pickle.load(f)
        vocab_size = len(tokenizer.word_index) + 1
        
        # B. Load (Feature Extractor)
        resnet = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
        feature_extractor = Model(inputs=resnet.inputs, outputs=resnet.output)
        
        # C. Build & Load Weights Caption Model
        caption_model = build_model(vocab_size, MAX_LENGTH)
        caption_model.load_weights('best_model.keras')
        optimizer = tf.keras.optimizers.Adam(learning_rate=2e-4, clipnorm=1.0)
        caption_model.compile(loss='categorical_crossentropy', optimizer=optimizer)
        
        return tokenizer, feature_extractor, caption_model

    except Exception as e:
        st.error(f"Terjadi kesalahan saat loading model: {e}")
        return None, None, None

tokenizer, feature_extractor, caption_model = load_resources()

# =================================================================================
# 4. FUNGSI UTILITY (Ekstraksi & Generasi)
# =================================================================================
def extract_features(image, model):
    # Resize gambar 
    image = image.resize(IMG_SIZE)
    img_array = img_to_array(image)
    
    # Reshape & Preprocess
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array) 
    
    # Prediksi
    feature = model.predict(img_array, verbose=0)

    # Reshape (1, 7, 7, 2048) -> (49, 2048)
    feature = np.reshape(feature, (49, 2048))
    return feature

def idx_to_word(integer, tokenizer):
    for word, index in tokenizer.word_index.items():
        if index == integer:
            return word
    return None

def generate_caption(model, tokenizer, image_feature, max_length):
    # Tambah dimensi batch
    image_feature = np.expand_dims(image_feature, axis=0)
    in_text = 'startseq'
    
    for i in range(max_length):
        sequence = tokenizer.texts_to_sequences([in_text])[0]
        sequence = pad_sequences([sequence], maxlen=max_length, padding='post')
        
        # Prediksi
        yhat = model.predict([image_feature, sequence], verbose=0)
        yhat = np.argmax(yhat)
        
        word = idx_to_word(yhat, tokenizer)
        
        if word is None:
            break
        
        in_text += ' ' + word
        
        if word == 'endseq':
            break
            
    return in_text.replace('startseq', '').replace('endseq', '').strip()

# =================================================================================
# 5. UI STREAMLIT 
# =================================================================================
st.title("📸 Image Caption Generator")
st.markdown("Upload gambar, dan AI akan membuat caption untuk Anda.")

st.markdown("### Pilih Gambar") 

uploaded_file = st.file_uploader("Pilih gambar (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None and caption_model is not None:
    image = Image.open(uploaded_file)
    
    col1, col2 = st.columns([1, 1]) 
    
    # Kolom 1: Gambar dan Tombol
    with col1:
        st.image(image, caption="Gambar Anda", use_container_width=True)
        generate_button = st.button("Generate Caption 🚀", use_container_width=True, type="primary")

    # Kolom 2: Hasil Prediksi
    with col2:
        st.markdown("### 📝 Hasil Prediksi")
        caption_placeholder = st.empty() 
        
        if generate_button:
            with st.spinner("Sedang menganalisis gambar..."):
                try:
                    # 1. Ekstrak Fitur
                    features = extract_features(image, feature_extractor)
                    
                    # 2. Generate Caption
                    caption = generate_caption(caption_model, tokenizer, features, MAX_LENGTH)
                    
                    # 3. Tampilkan
                    caption_placeholder.success(f"**{caption}**")
                    
                except Exception as e:
                    caption_placeholder.error(f"Error: {e}")
        else:
            caption_placeholder.info("Tekan tombol 'Generate Caption' untuk memulai.")