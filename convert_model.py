import tensorflow as tf
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Input, Dense, LSTM, Embedding, Dropout, Attention, Concatenate
import pickle
import h5py

tf.keras.config.enable_unsafe_deserialization()

print("Loading tokenizer...")
with open('tokenizer.pkl', 'rb') as f:
    tokenizer = pickle.load(f)

vocab_size = len(tokenizer.word_index) + 1
max_length = 34  

print(f"Vocab size: {vocab_size}")
print(f"Max length: {max_length}")

print("\nRebuilding model architecture...")
D_MODEL = 256

# Input layers
inputs1 = Input(shape=(49, 2048), name='image_input') # 2048 milik ResNet
inputs2 = Input(shape=(max_length,), name='text_input')

# Image encoder
fe1 = Dropout(0.5)(inputs1)
fe2 = Dense(D_MODEL, activation='relu')(fe1)

# Text encoder
se1 = Embedding(vocab_size, D_MODEL, mask_zero=True)(inputs2)
se2 = Dropout(0.5)(se1)
se3, state_h, state_c = LSTM(D_MODEL, return_sequences=False, return_state=True)(se2)

se3_expanded = tf.keras.layers.Reshape((1, D_MODEL))(se3)
context = Attention(name='attention')([se3_expanded, fe2])
context = tf.keras.layers.Reshape((D_MODEL,))(context)

# Decoder
decoder1 = Concatenate(name='concat')([se3, context])
decoder2 = Dense(D_MODEL, activation='relu')(decoder1)
decoder2 = Dropout(0.5)(decoder2)
outputs = Dense(vocab_size, activation='softmax')(decoder2)

new_model = Model(inputs=[inputs1, inputs2], outputs=outputs)

print("\nNew model architecture:")
print(new_model.summary())

print("\nLoading old model untuk ambil weights...")
try:
    old_model = load_model('best_model.keras', compile=False, safe_mode=False)
    
    print("\nCopying weights layer by layer...")
    for i, (new_layer, old_layer) in enumerate(zip(new_model.layers, old_model.layers)):
        try:
            # Skip Lambda layers
            if 'lambda' in old_layer.name.lower() or 'Lambda' in str(type(old_layer)):
                print(f"⊘ Skipped Lambda layer: {old_layer.name}")
                continue
            
            weights = old_layer.get_weights()
            if len(weights) > 0:
                new_layer.set_weights(weights)
                print(f"✓ Copied weights: {old_layer.name} -> {new_layer.name}")
            else:
                print(f"○ No weights: {old_layer.name}")
        except Exception as e:
            print(f"✗ Failed {old_layer.name}: {e}")
    
    print("\n" + "="*60)
    print("SUCCESS: Weights copied!")
    print("="*60)
    
except Exception as e:
    print(f"\Error loading old model: {e}")

# Compile model
optimizer = tf.keras.optimizers.Adam(learning_rate=2e-4, clipnorm=1.0)
new_model.compile(loss='categorical_crossentropy', optimizer=optimizer)

# Save model baru
print("\nSaving new model...")
new_model.save('best_model_rebuilt.keras')
print("Model baru tersimpan sebagai 'best_model_rebuilt.keras'")
print("\nGanti nama file di app.py dari 'best_model.keras' ke 'best_model_rebuilt.keras'")