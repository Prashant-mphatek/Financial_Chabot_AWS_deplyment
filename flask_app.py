import torch
import logging
logging.getLogger("pymilvus").setLevel(logging.CRITICAL)
import requests
import time
import os
from flask import Flask, request, jsonify, render_template, session, redirect, url_for
from werkzeug.utils import secure_filename
from deep_translator import GoogleTranslator
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TextClassificationPipeline
#from langchain_community.llms import Ollama
from langchain_ollama.llms import OllamaLLM
from langchain_community.document_loaders import TextLoader, PyPDFLoader, Docx2txtLoader, UnstructuredExcelLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_milvus import Milvus
from pymilvus import connections, utility
from langchain_core.prompts import PromptTemplate
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory

app = Flask(__name__)
app.secret_key = 'your-secret-key-change-this'
app.config['UPLOAD_FOLDER'] = 'temp_uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create upload directory
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ========= Credentials ==========
temp_credentials = {"12345": "pass123", "67890": "pass678", "11111": "pass111", "admin": "adminpass"}

# ========= User Types ==========
user_types = {"12345": "user", "67890": "user", "11111": "user", "admin": "admin"}

# ========= Sample Questions ==========
sample_questions = {
    "Account Queries": [
        "What is my account balance?",
        "Show me last 3 transactions"
    ],
    "Omnispay Info": [
        "What services does Omnispay provide?",
        "What is the Super Savings Campaign of omnispay?"
    ],
    "General Banking": [
    "كيف يمكنني التواصل مع دعم Omnispay عبر البريد الإلكتروني؟"
    ]
}

# ========= Global Variables ==========
intent_classifier = None
vectorstore_retriever = None
ollama_llm_dynamic = None
ollama_llm_rag = None
ollama_llm_general = None
rag_chain = None

# ========= Helper Functions ==========
def is_arabic(text):
    return any('\u0600' <= c <= '\u06FF' for c in text)

def translate_query(query):
    if is_arabic(query):
        translated = GoogleTranslator(source='auto', target='en').translate(query)
        return translated, 'ar'
    return query, 'en'

def translate_response(response, lang):
    if lang == 'ar':
        return GoogleTranslator(source='en', target='ar').translate(response)
    return response

# ========= Model Loaders ==========
def load_intent_classifier():
    global intent_classifier
    if intent_classifier is None:
        path = r"/mnt/c/Users/Prashant.Parhad/Desktop/NEW_FOLDER/Intent_Model_file"  # Use relative path
        if os.path.exists(path):
            tokenizer = AutoTokenizer.from_pretrained(path)
            model = AutoModelForSequenceClassification.from_pretrained(path)
            intent_classifier = TextClassificationPipeline(model=model, tokenizer=tokenizer)
        else:
            print("Warning: Intent classifier model not found. Using dummy classifier.")
            # You can add a fallback here or handle gracefully
    return intent_classifier

def load_vectorstore():
    global vectorstore_retriever
    if vectorstore_retriever is None:
        embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-base-en-v1.5")
        connections.connect(host="localhost", port="19530")
        if utility.has_collection("BankingRAGCollection_Omnispay_4_Aug_1"):
            vectorstore_retriever = Milvus(embedding_function=embeddings, 
                                         collection_name="BankingRAGCollection_Omnispay_4_Aug_1",
                                         connection_args={"host": "localhost", "port": "19530"}).as_retriever(search_kwargs={"k": 3})
    return vectorstore_retriever

def load_ollama_llm_dynamic():
    global ollama_llm_dynamic
    if ollama_llm_dynamic is None:
        try:
            ollama_llm_dynamic = OllamaLLM(model="llama3.2", temperature=0.1, base_url="http://localhost:11434")
            ollama_llm_dynamic.invoke("test")

        except Exception as e:
            print(f"Warning: Ollama connection failed: {e}")
            ollama_llm_dynamic = None
    return ollama_llm_dynamic

def load_ollama_llm_rag():
    global ollama_llm_rag
    if ollama_llm_rag is None:
        try:
            ollama_llm_rag = OllamaLLM(model="llama3.2", temperature=0.3, base_url="http://localhost:11434")
            ollama_llm_rag.invoke("test")

        except Exception as e:
            print(f"Warning: Ollama connection failed: {e}")
            ollama_llm_rag = None
    return ollama_llm_rag

def load_ollama_llm_general():
    global ollama_llm_general
    if ollama_llm_general is None:
        try:
            ollama_llm_general = OllamaLLM(model="llama3.2", temperature=0.7, base_url="http://localhost:11434")
            ollama_llm_general.invoke("test")

        except Exception as e:
            print(f"Warning: Ollama connection failed: {e}")
            ollama_llm_general = None
    return ollama_llm_general

def get_rag_chain():
    global rag_chain
    if rag_chain is None:
        retriever = load_vectorstore()
        llm = load_ollama_llm_rag()
        
        if retriever is None or llm is None:
            print("Warning: RAG chain cannot be initialized - missing retriever or LLM")
            return None
        
        try:
            memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
            prompt = PromptTemplate(
                input_variables=["context", "question", "chat_history"],
                template="""
You are a professional banking assistant helping customers with Omnispay and banking services.

INSTRUCTIONS:
1. Give direct, clear answers using the provided information
2. Be concise and professional - avoid phrases like "based on available information" or "according to the context"
3. Answer naturally as if you have this knowledge readily available
4. If the information doesn't fully answer the question, provide what you can and suggest contacting support
5. Match the user's question style - if they ask simply, answer simply
6. For yes/no questions, start with "Yes" or "No" then provide brief details
7. Keep answers focused and readable

---
Information Available:
{context}

---
Previous Conversation:
{chat_history}

---
Customer Question: {question}

---
Provide a clear, helpful response:
"""
            )
            rag_chain = ConversationalRetrievalChain.from_llm(
                llm=llm,
                retriever=retriever,
                memory=memory,
                combine_docs_chain_kwargs={"prompt": prompt}
            )
        except Exception as e:
            print(f"Error creating RAG chain: {e}")
            rag_chain = None
    return rag_chain

def call_direct_llm_for_banking(user_query, api_context, account_no):
    """Direct LLM call for banking API queries with specific prompts"""
    
    llm = load_ollama_llm_dynamic()
    
    if llm is None:
        # Fallback response when Ollama is not available
        if "balance" in user_query.lower():
            # Extract balance from api_context
            try:
                lines = api_context.split('\n')
                for line in lines:
                    if 'Balance:' in line:
                        balance = line.split('Balance:')[1].strip()
                        return f"Your account balance is {balance}"
            except:
                pass
        elif "transaction" in user_query.lower():
            # Format transactions from api_context
            try:
                lines = api_context.split('\n')
                transactions = [line for line in lines if line.strip() and 'Transactions:' not in line and 'Account:' not in line]
                if transactions:
                    result = "Your recent transactions:\n"
                    for trans in transactions:
                        result += f"• {trans}\n"
                    return result.strip()
            except:
                pass
        
        return "I can see your account information, but I'm unable to process it right now due to a system issue. Please try again later or contact support."
    
    banking_prompt = f"""You are a banking assistant providing account information. Use ONLY the provided account data to answer the user's question accurately and specifically.

ACCOUNT DATA:
{api_context}

USER QUESTION: {user_query}

INSTRUCTIONS:
- Use ONLY the account data provided above
- Be specific and accurate with amounts and descriptions
- If user asks for "last 2", "last two", or specific number of transactions, show only that many (starting from the top of the list)
- If user asks for "recent transactions" or just "transactions", show all available
- For balance queries, state the exact amount with currency symbol
- Format transaction responses clearly with amount, description, and type
- Be concise and direct
- Do not add disclaimers about "real-time access" or "estimates"
- Always start your response directly with the requested information

ANSWER:"""

    try:
        response = llm.invoke(banking_prompt)
        return response
    except Exception as e:
        return f"Service temporarily unavailable. Please try again later. (Error: {str(e)})"

# ========= API Functions ==========
def get_balance_data(account_no):
    """Get raw balance data from API"""
    try:
        r = requests.get("http://localhost:8082/balance", params={"accountno": account_no})
        if r.status_code == 200:
            data = r.json()
            if "balance" in data:
                return {"success": True, "data": data, "error": None}
            else:
                return {"success": False, "data": None, "error": "Balance not found in response"}
        return {"success": False, "data": None, "error": f"API error: {r.status_code}"}
    except Exception as e:
        return {"success": False, "data": None, "error": str(e)}

def get_transactions_data(account_no):
    """Get raw transactions data from API"""
    try:
        r = requests.get("http://localhost:8082/transactions", params={"accountno": account_no})
        if r.status_code == 200:
            txns = r.json().get('transactions', [])
            if not txns:
                return {"success": False, "data": None, "error": "No transactions found"}
            return {"success": True, "data": {"accountno": account_no, "transactions": txns}, "error": None}
        return {"success": False, "data": None, "error": f"API error: {r.status_code}"}
    except Exception as e:
        return {"success": False, "data": None, "error": str(e)}

# ========= Routes ==========
@app.route('/')
def home():
    if 'logged_in' not in session or not session['logged_in']:
        return redirect(url_for('login'))
    return render_template('pages-faq.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        data = request.get_json()
        account_no = data.get('account_no')
        password = data.get('password')
        
        if account_no in temp_credentials and temp_credentials[account_no] == password:
            session['logged_in'] = True
            session['account_no'] = account_no
            session['user_type'] = user_types.get(account_no, 'user')
            session['chat_history'] = []
            return jsonify({"success": True})
        else:
            return jsonify({"success": False, "error": "Invalid credentials"})
    
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

@app.route('/static_questions')
def get_static_questions():
    """Return sample questions organized by category"""
    all_questions = []
    for category, questions in sample_questions.items():
        all_questions.extend(questions)
    return jsonify({"questions": all_questions})

@app.route('/user_info')
def get_user_info():
    """Return current user information"""
    if 'logged_in' not in session or not session['logged_in']:
        return jsonify({"error": "Not logged in"}), 401
    
    return jsonify({
        "account_no": session.get('account_no'),
        "user_type": session.get('user_type', 'user')
    })

@app.route('/chat', methods=['POST'])
def chat():
    if 'logged_in' not in session or not session['logged_in']:
        return jsonify({"error": "Not logged in"}), 401
    
    data = request.get_json()
    query = data.get('question', '').strip()
    
    if not query:
        return jsonify({"error": "No question provided"}), 400
    
    try:
        account_no = session['account_no']
        chat_history = session.get('chat_history', [])
        
        # Translation
        translated_query, detected_lang = translate_query(query)
        
        # Intent Classification
        classifier = load_intent_classifier()
        result = classifier(translated_query)[0]
        intent = result['label'].lower()
        confidence = round(result['score'], 3)
        
        # Prepare query for analysis
        query_lc = translated_query.lower()
        
        # Context-aware routing for follow-up questions
        is_followup_about_omnispay = False
        if chat_history and len(chat_history) > 0:
            recent_context = " ".join([msg for user_msg, bot_msg in chat_history[-2:] for msg in [user_msg, bot_msg]]).lower()
            
            omnispay_followup_keywords = ["credit period", "fees", "charges", "how long", "validity", "process", "steps", "requirements"]
            general_banking_keywords = ["upi", "digital payment", "bank", "atm", "debit", "credit card", "banking"]
            
            has_omnispay_context = "omnispay" in recent_context
            has_followup_keywords = any(keyword in query_lc for keyword in omnispay_followup_keywords)
            is_general_banking = any(keyword in query_lc for keyword in general_banking_keywords)
            
            if (has_omnispay_context and has_followup_keywords and 
                not is_general_banking and confidence < 0.5):
                is_followup_about_omnispay = True
        
        # Query processing logic
        transaction_keywords = ["transaction", "transactions", "recent", "statement", "history", "last", "latest", "previous", "payment", "payments", "transfer", "transfers"]
        number_keywords = ["two", "three", "four", "five", "2", "3", "4", "5", "few", "several"]
        
        is_transaction_query = any(word in query_lc for word in transaction_keywords) or \
                              (any(word in query_lc for word in number_keywords) and any(trans_word in query_lc for trans_word in ["transaction", "transactions", "payment", "payments"]))
        is_balance_query = "balance" in query_lc
        
        if intent == "label_0" or (intent != "label_1" and intent != "label_2" and (is_balance_query or is_transaction_query)):
            # ===== DYNAMIC/BANKING API PATH - DIRECT LLM =====
            if is_balance_query:
                api_result = get_balance_data(account_no)
            else:
                api_result = get_transactions_data(account_no)
            
            if not api_result["success"]:
                response = f"❌ {api_result['error']}"
            else:
                # Format API context for direct LLM
                if is_balance_query:
                    api_context = f"Account: {api_result['data']['accountno']}\nBalance: ₹{api_result['data']['balance']:.2f}"
                else:
                    transactions = api_result['data']['transactions']
                    api_context = f"Account: {api_result['data']['accountno']}\nTransactions:\n"
                    for i, txn in enumerate(transactions, 1):
                        api_context += f"{i}. {txn['desc']} - ₹{abs(txn['amount'])} ({txn['type']})\n"
                
                response = call_direct_llm_for_banking(
                    user_query=translated_query,
                    api_context=api_context,
                    account_no=account_no
                )
                
        elif intent == "label_1" or is_followup_about_omnispay:
            # ===== RAG PATH - RAG CHAIN =====
            rag_chain = get_rag_chain()
            if rag_chain is None:
                response = "I'm sorry, I'm unable to access the knowledge base right now. Please try again later or contact support for assistance with Omnispay questions."
            else:
                try:
                    result = rag_chain.invoke({"question": translated_query})
                    response = result["answer"]
                except Exception as e:
                    response = f"I'm having trouble accessing information right now. Please try again later. (Error: {str(e)})"
            
        else:
            # ===== GENERAL QUERIES PATH - GENERAL LLM =====
            general_llm = load_ollama_llm_general()
            if general_llm is None:
                # Provide basic fallback responses for common banking questions
                query_lower = translated_query.lower()
                if "upi" in query_lower:
                    response = "UPI (Unified Payments Interface) is a real-time payment system that allows instant money transfers between bank accounts through mobile applications. It's widely used in India for quick and secure digital payments."
                elif "credit card" in query_lower or "بطاقة الائتمان" in query_lower:
                    response = "A credit card is a payment card that allows you to borrow money from a bank to make purchases. You must repay the borrowed amount, usually with interest if not paid within the grace period."
                elif "debit" in query_lower:
                    response = "A debit card is linked directly to your bank account and allows you to spend money you already have. When you use it, money is immediately withdrawn from your account."
                elif "atm" in query_lower:
                    response = "An ATM (Automated Teller Machine) is a banking outlet that allows customers to complete basic transactions without aid from a branch representative, such as cash withdrawals, balance inquiries, and deposits."
                else:
                    response = "I apologize, but I'm unable to process your request right now due to a system issue. Please try again later or contact your bank directly for assistance."
            else:
                general_prompt = f"""You are a professional banking assistant providing quick, helpful answers.

INSTRUCTIONS:
1. Give concise, easy-to-understand answers about banking topics
2. Keep responses brief but informative - avoid long explanations
3. For complex topics, provide key points in simple terms
4. If you don't know specific bank policies, suggest contacting their bank
5. Be friendly and professional

USER QUESTION: {translated_query}

Give a brief, helpful answer:"""
                
                try:
                    response = general_llm.invoke(general_prompt)
                except Exception as e:
                    response = f"Service temporarily unavailable. Please try again later. (Error: {str(e)})"
        
        # Translate response if needed
        response = translate_response(response, detected_lang)
        
        # Update chat history
        chat_history.append((query, response))
        session['chat_history'] = chat_history
        
        return jsonify({"response": response})
        
    except Exception as e:
        return jsonify({"error": f"Error processing query: {str(e)}"}), 500

@app.route('/upload', methods=['POST'])
def upload_files():
    if 'logged_in' not in session or not session['logged_in']:
        return jsonify({"error": "Not logged in"}), 401
    
    if session.get('user_type') != 'admin':
        return jsonify({"error": "Access denied. Admin privileges required."}), 403
    
    if 'files' not in request.files:
        return jsonify({"error": "No files provided"}), 400
    
    files = request.files.getlist('files')
    if not files or files[0].filename == '':
        return jsonify({"error": "No files selected"}), 400
    
    try:
        raw_docs = []
        for file in files:
            if file.filename and file.filename.endswith(('.txt', '.pdf', '.docx', '.xlsx')):
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)
                
                if filename.endswith('.pdf'):
                    loader = PyPDFLoader(filepath)
                elif filename.endswith('.docx'):
                    loader = Docx2txtLoader(filepath)
                elif filename.endswith('.xlsx'):
                    loader = UnstructuredExcelLoader(filepath)
                else:
                    loader = TextLoader(filepath)
                
                raw_docs.extend(loader.load())
        
        if raw_docs:
            splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
            chunks = splitter.split_documents(raw_docs)
            
            embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-base-en-v1.5")
            Milvus.from_documents(
                chunks, 
                embeddings,
                collection_name="BankingRAGCollection_Omnispay_4_Aug_1",
                connection_args={"host": "localhost", "port": "19530"},
                drop_old=False
            )
            
            return jsonify({"success": True, "message": "Files uploaded and processed successfully"})
        else:
            return jsonify({"error": "No valid documents processed"}), 400
            
    except Exception as e:
        return jsonify({"error": f"Error processing files: {str(e)}"}), 500

if __name__ == '__main__':
    # Initialize models on startup
    print("Loading models...")
    load_intent_classifier()
    load_vectorstore()
    load_ollama_llm_dynamic()
    load_ollama_llm_rag()
    load_ollama_llm_general()
    print("Models loaded successfully!")
    
    app.run(debug=True, host='0.0.0.0', port=8503)
