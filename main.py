from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pickle
import re
from nltk.stem.porter import PorterStemmer
import nltk

# NLTK data download (Zaroori hai processing ke liye)
nltk.download('stopwords')

app = FastAPI()

# 🛡️ CORS Fix: Next.js se connect karne ke liye
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Model aur Vectorizer load karo (Check karo ki ye files folder mein hain)
try:
    model = pickle.load(open('trained_model.sav', 'rb'))
    vectorizer = pickle.load(open('vectorizer.sav', 'rb'))
except FileNotFoundError:
    print("Error: Model ya Vectorizer file nahi mili!")

port_stem = PorterStemmer()

def stemming(content):
    # Text cleaning logic
    stemmed_content = re.sub('[^a-zA-Z]',' ', content).lower().split()
    stemmed_content = [port_stem.stem(word) for word in stemmed_content]
    return ' '.join(stemmed_content)

class TweetInput(BaseModel):
    text: str

@app.post("/predict")
async def predict(data: TweetInput):
    # 1. Pre-process input
    processed_text = stemming(data.text)
    # 2. Vectorize
    vector_input = vectorizer.transform([processed_text])
    # 3. Predict
    prediction = model.predict(vector_input)
    
    # Logic: 0 = Negative, 1 = Positive (Sentiment140 ke hisaab se)
    sentiment = "Positive" if prediction[0] != 0 else "Negative"
    return {"sentiment": sentiment}

@app.get("/")
def home():
    return {"status": "API is running successfully"}