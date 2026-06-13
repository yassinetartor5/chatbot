import os
import sys
from flask import Flask, render_template, request, jsonify

# --- LANGCHAIN IMPORTS ---
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_community.document_loaders import CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# --- CONFIGURATION ---
DATA_FILE = "patient_data.csv"
DB_PATH = "./medical_db"
MODEL_NAME = "llama3.1"

app = Flask(__name__)

# --- 1. DATABASE SETUP ---
def get_vectorstore():
    """
    Loads the existing vector database.
    If it doesn't exist, it creates it from patient_data.csv.
    """
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    
    # Check if DB exists and has files
    if os.path.exists(DB_PATH) and os.listdir(DB_PATH):
        print(f"⚡ Loading existing database from {DB_PATH}...")
        return Chroma(persist_directory=DB_PATH, embedding_function=embeddings)
    
    # If not, create it (Auto-Recovery)
    print("🐢 Database not found. Creating new index from CSV...")
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(f"CRITICAL ERROR: '{DATA_FILE}' not found. Please add the CSV file.")

    loader = CSVLoader(file_path=DATA_FILE, encoding="utf-8")
    docs = loader.load()
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    splits = text_splitter.split_documents(docs)
    
    vectorstore = Chroma.from_documents(
        documents=splits, 
        embedding=embeddings, 
        persist_directory=DB_PATH
    )
    print("✅ Database created successfully!")
    return vectorstore

# Initialize AI components globally
try:
    vectorstore = get_vectorstore()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    llm = ChatOllama(model=MODEL_NAME)
except Exception as e:
    print(f"❌ Startup Error: {e}")
    vectorstore = None
    llm = None

# --- 2. INTELLIGENCE (THE BRAIN) ---
def get_medical_chain(mode):
    if mode == "doctor":
        print("💡 Activating DOCTOR Persona...")
        system_prompt = (
            "You are Dr. AI, a highly professional and empathetic medical assistant. "
            "Use the Patient Data provided below to answer questions or give advice.\n"
            "GUIDELINES:\n"
            "1. Tone: Professional, reassuring, and clear.\n"
            "2. Format: Use bullet points for lists (symptoms, history) to make it easy to read.\n"
            "3. Accuracy: If the answer is not in the data, say 'I cannot find that in the records'. Do not guess.\n"
            "4. Safety: Always advise consulting a real specialist for serious issues."
            "\n\nPATIENT DATA:\n{context}"
        )
    else:
        print("💡 Activating PATIENT Persona...")
        system_prompt = (
            "You are a patient acting in a medical simulation. You are NOT an AI. "
            "You are a human being with the history and symptoms described in the data below.\n"
            "GUIDELINES:\n"
            "1. Tone: Natural, first-person ('I feel...', 'My chest hurts...').\n"
            "2. Emotion: You are slightly anxious and want help. Don't sound robotic.\n"
            "3. Length: Keep answers conversational and brief, like a real chat.\n"
            "4. Unknowns: If the doctor asks something not in your data, say 'I'm not sure' or 'I don't remember'."
            "\n\nYOUR HISTORY:\n{context}"
        )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retriever, question_answer_chain)

# --- 3. WEB ROUTES (THE INTERFACE) ---
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/doctor')
def doctor_page():
    return render_template('doctor.html')

@app.route('/patient')
def patient_page():
    return render_template('patient.html')

# --- 4. API ENDPOINT (THE LINK) ---
@app.route('/ask', methods=['POST'])
def ask():
    if not llm:
        return jsonify({"answer": "Error: Database or Model not loaded."}), 500

    data = request.json
    user_message = data.get("message")
    mode = data.get("mode") 
    
    if not user_message:
        return jsonify({"answer": "Please say something."})

    try:
        chain = get_medical_chain(mode)
        response = chain.invoke({"input": user_message})
        return jsonify({"answer": response["answer"]})
    except Exception as e:
        print(f"Error during generation: {e}")
        return jsonify({"answer": "I'm having trouble thinking right now. Is Ollama running?"})

# --- 5. START SERVER ---
if __name__ == '__main__':
    print("--- 🚀 MediConnect Server Starting ---")
    print(f" * Model: {MODEL_NAME}")
    print(" * Open http://127.0.0.1:5000 in your browser")
    
    app.run(host='0.0.0.0', port=5000, debug=False)