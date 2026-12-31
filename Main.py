
import os
import numpy as np
import pandas as pd
import cv2
import pytesseract
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CSV_PATH = os.path.join(BASE_DIR, "english.csv")

IMAGE_FOLDER = os.path.join(BASE_DIR, "Img")

MODEL_PATH = os.path.join(BASE_DIR, "handwriting_rnn.keras")

# Update if Tesseract is installed elsewhere
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

SEQUENCE_LENGTH = 40
STEP = 3
EPOCHS = 20
BATCH_SIZE = 64

print("\nCHARACTER LEVEL RNN TEXT GENERATION")
print("=" * 45)

# ==========================================
# 2. LOAD DATASET
# ==========================================

if not os.path.exists(CSV_PATH):
    raise FileNotFoundError("english.csv not found!")

df = pd.read_csv(CSV_PATH)

print("\nDataset Shape:", df.shape)
print("\nDataset Preview:")
print(df.head())

if "image" not in df.columns:
    raise ValueError("CSV must contain an image column.")

# ==========================================
# 3. OCR TEXT EXTRACTION
# ==========================================

texts = []
images_found = 0
images_missing = 0

print("\nExtracting text from handwritten images...")

for index, row in df.iterrows():

    image_name = str(row["image"])

    # Support CSV paths such as Img/img001-001.png
    image_path = os.path.join(
        BASE_DIR,
        image_name.replace("/", os.sep)
    )

    # Try inside Img folder if path is not found
    if not os.path.exists(image_path):

        image_path = os.path.join(
            IMAGE_FOLDER,
            os.path.basename(image_name)
        )

    if not os.path.exists(image_path):

        images_missing += 1

        if index < 10:
            print("Missing image:", image_name)

        continue

    images_found += 1

    try:

        image = cv2.imread(image_path)

        if image is None:
            print("Unable to read:", image_path)
            continue

        # Convert to grayscale
        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        # Resize for better OCR
        gray = cv2.resize(
            gray,
            None,
            fx=2,
            fy=2,
            interpolation=cv2.INTER_CUBIC
        )

        # Reduce noise
        gray = cv2.GaussianBlur(
            gray,
            (3, 3),
            0
        )

        # Improve contrast
        _, processed = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        # OCR extraction
        text = pytesseract.image_to_string(
            processed,
            config="--psm 6"
        )

        text = text.strip()

        if text:

            texts.append(text)

        if (index + 1) % 100 == 0:
            print(
                f"Processed {index + 1}/{len(df)} images"
            )

    except Exception as e:

        print("OCR Error:", image_path, e)

print("\nImages Found:", images_found)
print("Images Missing:", images_missing)
print("Extracted Text Samples:", len(texts))

# ==========================================
# 4. CREATE TEXT CORPUS
# ==========================================

corpus = " ".join(texts)

corpus = corpus.replace("\n", " ")

print("\nCorpus Length:", len(corpus))

# Save extracted text for checking OCR quality
with open(
    os.path.join(BASE_DIR, "extracted_text.txt"),
    "w",
    encoding="utf-8"
) as file:

    file.write(corpus)

if len(corpus) < 100:

    raise ValueError(
        "OCR extracted too little text. "
        "Check image paths, Tesseract installation, "
        "or use a handwriting recognition model."
    )

# ==========================================
# 5. CHARACTER ENCODING
# ==========================================

chars = sorted(set(corpus))

char_to_index = {
    char: index
    for index, char in enumerate(chars)
}

index_to_char = {
    index: char
    for index, char in enumerate(chars)
}

vocab_size = len(chars)

print("\nVocabulary Size:", vocab_size)

# ==========================================
# 6. CREATE TRAINING SEQUENCES
# ==========================================

X = []
y = []

print("\nCreating character sequences...")

for i in range(
    0,
    len(corpus) - SEQUENCE_LENGTH,
    STEP
):

    sequence = corpus[
        i:i + SEQUENCE_LENGTH
    ]

    next_char = corpus[
        i + SEQUENCE_LENGTH
    ]

    X.append([
        char_to_index[char]
        for char in sequence
    ])

    y.append(
        char_to_index[next_char]
    )

X = np.array(
    X,
    dtype=np.int32
)

y = np.array(
    y,
    dtype=np.int32
)

print("Input Shape:", X.shape)
print("Target Shape:", y.shape)

# ==========================================
# 7. BUILD RNN MODEL
# ==========================================

model = Sequential([

    Embedding(
        input_dim=vocab_size,
        output_dim=64
    ),

    LSTM(
        128,
        return_sequences=False
    ),

    Dropout(0.2),

    Dense(
        vocab_size,
        activation="softmax"
    )

])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nModel Summary:")
model.summary()

# ==========================================
# 8. TRAIN MODEL
# ==========================================

early_stop = EarlyStopping(
    monitor="loss",
    patience=3,
    restore_best_weights=True
)

print("\nTraining RNN Model...")

history = model.fit(
    X,
    y,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stop],
    verbose=1
)

print("\nTraining Completed!")

# ==========================================
# 9. SAVE MODEL
# ==========================================

model.save(MODEL_PATH)

np.save(
    os.path.join(BASE_DIR, "characters.npy"),
    np.array(chars)
)

print("\nModel Saved:", MODEL_PATH)

# ==========================================
# 10. TEXT GENERATION FUNCTION
# ==========================================

def generate_text(
    seed_text,
    length=200,
    temperature=0.8
):

    generated_text = seed_text

    for _ in range(length):

        sequence = generated_text[
            -SEQUENCE_LENGTH:
        ]

        if len(sequence) < SEQUENCE_LENGTH:

            sequence = sequence.rjust(
                SEQUENCE_LENGTH,
                " "
            )

        encoded = []

        for char in sequence:

            encoded.append(
                char_to_index.get(
                    char,
                    char_to_index.get(" ", 0)
                )
            )

        x_input = np.array(
            [encoded],
            dtype=np.int32
        )

        prediction = model.predict(
            x_input,
            verbose=0
        )[0]

        prediction = np.log(
            prediction + 1e-8
        ) / temperature

        prediction = np.exp(prediction)

        prediction = prediction / np.sum(
            prediction
        )

        next_index = np.random.choice(
            len(prediction),
            p=prediction
        )

        next_char = index_to_char[
            next_index
        ]

        generated_text += next_char

    return generated_text

# ==========================================
# 11. GENERATE NEW TEXT
# ==========================================

seed = "The "

generated = generate_text(
    seed_text=seed,
    length=300,
    temperature=0.8
)

print("\nGenerated Text:")
print("=" * 45)
print(generated)

with open(
    os.path.join(BASE_DIR, "generated_text.txt"),
    "w",
    encoding="utf-8"
) as file:

    file.write(generated)

# ==========================================
# 12. TRAINING LOSS GRAPH
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.title("Character-Level RNN Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.legend()
plt.grid(True)

plt.savefig(
    os.path.join(BASE_DIR, "training_loss.png")
)

plt.show()

# ==========================================
# 13. TRAINING ACCURACY GRAPH
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.title("Character-Level RNN Training Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.legend()
plt.grid(True)

plt.savefig(
    os.path.join(BASE_DIR, "training_accuracy.png")
)

plt.show()

print("\nAll Tasks Completed Successfully!")
