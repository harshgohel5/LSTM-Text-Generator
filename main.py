import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer 
from tensorflow.keras.models import Sequential 
from tensorflow.keras.layers import Embedding, LSTM ,Dense

with open("dataset/shakespeare.txt","r",encoding="utf-8") as file:
    text = file.read()

print("Dataset loaded successfully!")
print("Total characters:",len(text))

tokenizer =Tokenizer()
tokenizer.fit_on_texts([text])

sequence = tokenizer.texts_to_sequences([text])[0]

vocab_size=len(tokenizer.word_index)+1

print('Vocabulary Size:',vocab_size)
print("First 20 Tokens:",sequence[:20])

sequence_length =20
input_sequences = []

for i in range(sequence_length,len(sequence)):

    input_sequences.append(sequence[i-sequence_length:i+1])

input_sequences=np.array(input_sequences)

x= input_sequences[:,:-1]
y= input_sequences[:,-1]

print("x shape:",x.shape)
print("y shape:",y.shape)

model=Sequential()

model.add(
    Embedding(
        input_dim=vocab_size,
        output_dim=100,
        input_length=x.shape[1]

    )
)
model.add(
    LSTM(
    150
    )
)

model.add(
    Dense(
        vocab_size,
        activation="softmax"
    )
)
model.compile(
loss="sparse_categorical_crossentropy",

optimizer="adam",
metrics=["accuracy"]

)
model.summary()

model.fit(
    x,
    y,
    epochs=10,
    batch_size=128
)
model.save("lstm_text_generator.keras")

print("Model saved successfully!")

