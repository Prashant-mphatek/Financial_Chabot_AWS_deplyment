import torch
import logging
logging.getLogger("pymilvus").setLevel(logging.CRITICAL)
import requests
import streamlit as st
import time
import os
from deep_translator import GoogleTranslator
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TextClassificationPipeline
from langchain_community.llms import Ollama
from langchain_community.document_loaders import TextLoader, PyPDFLoader, Docx2txtLoader, UnstructuredExcelLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_milvus import Milvus
from pymilvus import connections, utility
from langchain_core.prompts import PromptTemplate
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory

# ========= Streamlit Config ==========
st.set_page_config(page_title="Banking Assistant", layout="centered")

# ========= Professional Banking UI Styling ==========
st.markdown("""
<style>
/* Professional Banking Theme */
# .main {
#     background-color: #f8f9fa;
#     font-family: "Segoe UI", Tahoma, Geneva, Verdana, sans-serif;
# }
.main {
    background-color: #ffffff !important;
}

# .stApp {
#     background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
# }
.stApp {
    background-color: white !important;
    color: #000000;
}


/* Sample Questions Container */
.sample-questions {
    background: white;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    margin-bottom: 20px;
    border: 1px solid #e0e6ed;
}

/* Button Styling */
.stButton > button {
    width: 100%;
    height: auto;
    min-height: 60px;
    white-space: normal;
    word-wrap: break-word;
    padding: 12px 16px;
    margin: 8px 0;
    background: linear-gradient(90deg, #4CAF50, #45a049);
    color: white;
    border: none;
    border-radius: 8px;
    font-size: 14px;
    font-weight: 500;
    transition: all 0.3s ease;
    box-shadow: 0 2px 4px rgba(0,0,0,0.1);
}

.stButton > button:hover {
    background: linear-gradient(90deg, #45a049, #4CAF50);
    transform: translateY(-2px);
    box-shadow: 0 4px 8px rgba(0,0,0,0.2);
}

/* Account Queries - Blue Theme */
div[data-testid="column"]:nth-child(1) .stButton > button {
    background: linear-gradient(90deg, #2196F3, #1976D2);
}

div[data-testid="column"]:nth-child(1) .stButton > button:hover {
    background: linear-gradient(90deg, #1976D2, #2196F3);
}

/* Omnispay Info - Green Theme */
div[data-testid="column"]:nth-child(2) .stButton > button {
    background: linear-gradient(90deg, #4CAF50, #388E3C);
}

div[data-testid="column"]:nth-child(2) .stButton > button:hover {
    background: linear-gradient(90deg, #388E3C, #4CAF50);
}

/* General Banking - Purple Theme */
div[data-testid="column"]:nth-child(3) .stButton > button {
    background: linear-gradient(90deg, #9C27B0, #7B1FA2);
}

div[data-testid="column"]:nth-child(3) .stButton > button:hover {
    background: linear-gradient(90deg, #7B1FA2, #9C27B0);
}

/* Chat Messages */
.stChatMessage {
    background: white;
    border-radius: 10px;
    padding: 15px;
    margin: 10px 0;
    box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    border: 1px solid #e0e6ed;
}

/* Chat Input */
.stChatInput {
    background: white;
    border-radius: 25px;
    border: 2px solid #4CAF50;
    padding: 10px 20px;
}

/* Title Styling */
h1 {
    color: white;
    text-align: center;
    text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    margin-bottom: 30px;
}

/* Section Headers */
h3 {
    color: #2c3e50;
    margin-bottom: 20px;
    text-align: center;
    font-weight: 600;
}

/* Column Headers */
.stMarkdown h4, .stMarkdown strong {
    color: #34495e;
    text-align: center;
    margin-bottom: 15px;
    font-size: 18px;
    font-weight: 600;
}

/* Progress Bar */
.stProgress {
    background: linear-gradient(90deg, #4CAF50, #45a049);
}

/* Responsive Design */
@media (max-width: 768px) {
    .stButton > button {
        font-size: 12px;
        min-height: 50px;
        padding: 10px 12px;
    }
}
</style>
""", unsafe_allow_html=True)
st.title("🏦 Banking Chatbot")

# ========= Simple Login ==========
temp_credentials = {"12345": "pass123", "67890": "pass678", "11111": "pass111"}
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if not st.session_state.logged_in:
    with st.sidebar:
        st.header("🔐 Login Required")
        acc = st.text_input("Account No")
        pwd = st.text_input("Password", type="password")
        if st.button("Login"):
            if acc in temp_credentials and temp_credentials[acc] == pwd:
                st.session_state.logged_in = True
                st.session_state.accountno = acc
                st.rerun()
            else:
                st.error("❌ Invalid Credentials")
    st.stop()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "sample_query" not in st.session_state:
    st.session_state.sample_query = None
# ========= Sample Questions (Always Visible at Top) ==========
with st.container():
    st.markdown('<div class="sample-questions">'  , unsafe_allow_html=True)
    st.markdown("### 💡 Try these sample questions:")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**🏦 Account Queries**")
        if st.button("What is my account balance?", key="top_sample1"):
            st.session_state.sample_query = "What is my account balance?"
            st.rerun()
        if st.button("Show me last 3 transactions", key="top_sample2"):
            st.session_state.sample_query = "Show me last 3 transactions"
            st.rerun()
    
    with col2:
        st.markdown("**📚 Omnispay Info**")
        if st.button("What is Omnispay?", key="top_sample3"):
            st.session_state.sample_query = "What is Omnispay?"
            st.rerun()
        if st.button("What is the Super Savings Campaign of omnispay?", key="top_sample4"):
            st.session_state.sample_query = "What is the Super Savings Campaign of omnispay?"
            st.rerun()
    
    with col3:
        st.markdown("**💬 General Banking**")
        if st.button("What is UPI?", key="top_sample5"):
            st.session_state.sample_query = "What is UPI?"
            st.rerun()
        if st.button("ما هي بطاقة الائتمان?", key="top_sample6"):
            st.session_state.sample_query = "ما هي بطاقة الائتمان?"
            st.rerun()
    
    st.markdown("---")
    st.markdown("</div>", unsafe_allow_html=True)

# ========= Real-time Response Generation ==========
def stream_response(response_text):
    """Stream response text in real-time for better UX"""
    if response_text:
        placeholder = st.empty()
        displayed_text = ""
        words = response_text.split()
        
        for i, word in enumerate(words):
            displayed_text += word + " "
            placeholder.markdown(displayed_text + "▌")  # Cursor effect
            time.sleep(0.05)  # Adjust speed as needed
        
        # Final display without cursor
        placeholder.markdown(displayed_text)
        return placeholder
    return None


# ========= Translation ==========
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

# ========= Loaders ==========
@st.cache_resource
def load_intent_classifier():
    path = "/home/omnispaydev/prashant/Chatbot_code/intent_classifier_model"
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path)
    return TextClassificationPipeline(model=model, tokenizer=tokenizer)

@st.cache_resource
def load_vectorstore():
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-base-en-v1.5")
    connections.connect(host="localhost", port="19530")
    if utility.has_collection("BankingRAGCollection_Omnispay_4_Aug_1"):
        return Milvus(embedding_function=embeddings, collection_name="BankingRAGCollection_Omnispay_4_Aug_1",
                      connection_args={"host": "localhost", "port": "19530"}).as_retriever(search_kwargs={"k": 3})
    return None

@st.cache_resource
def load_ollama_llm_dynamic():
    return Ollama(model="llama3.2", temperature=0.1)

@st.cache_resource
def load_ollama_llm_rag():
    return Ollama(model="llama3.2", temperature=0.3)

@st.cache_resource
def load_ollama_llm_general():
    return Ollama(model="llama3.2", temperature=0.7)

def call_direct_llm_for_banking(user_query, api_context, account_no):
    """Direct LLM call for banking API queries with specific prompts"""
    
    llm = load_ollama_llm_dynamic()
    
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
        return f"Error generating response: {str(e)}"

@st.cache_resource
def get_chain():
    retriever = load_vectorstore()
    llm = load_ollama_llm_rag()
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
    return ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        combine_docs_chain_kwargs={"prompt": prompt}
    )

@st.cache_resource
def get_general_chain():
    """General LLM chain for non-RAG queries"""
    return load_ollama_llm_general()

# ========= API Functions ==========
def get_balance_data():
    """Get raw balance data from API"""
    acc = st.session_state.accountno
    try:
        r = requests.get("http://localhost:8082/balance", params={"accountno": acc})
        if r.status_code == 200:
            data = r.json()
            if "balance" in data:
                return {"success": True, "data": data, "error": None}
            else:
                return {"success": False, "data": None, "error": "Balance not found in response"}
        return {"success": False, "data": None, "error": f"API error: {r.status_code}"}
    except Exception as e:
        return {"success": False, "data": None, "error": str(e)}

def get_transactions_data():
    """Get raw transactions data from API"""
    acc = st.session_state.accountno
    try:
        r = requests.get("http://localhost:8082/transactions", params={"accountno": acc})
        if r.status_code == 200:
            txns = r.json().get('transactions', [])
            if not txns:
                return {"success": False, "data": None, "error": "No transactions found"}
            return {"success": True, "data": {"accountno": acc, "transactions": txns}, "error": None}
        return {"success": False, "data": None, "error": f"API error: {r.status_code}"}
    except Exception as e:
        return {"success": False, "data": None, "error": str(e)}

# ========= File Upload ==========
st.sidebar.markdown("### 📂 Upload Knowledge Files")
uploaded_files = st.sidebar.file_uploader("Upload .txt, .pdf, .docx, .xlsx", type=["txt", "pdf", "docx", "xlsx"], accept_multiple_files=True)
if uploaded_files:
    raw_docs = []
    os.makedirs("temp_uploads", exist_ok=True)
    for file in uploaded_files:
        path = os.path.join("temp_uploads", file.name)
        with open(path, "wb") as f:
            f.write(file.read())
        loader = PyPDFLoader(path) if file.name.endswith(".pdf") else \
                 Docx2txtLoader(path) if file.name.endswith(".docx") else \
                 UnstructuredExcelLoader(path) if file.name.endswith(".xlsx") else \
                 TextLoader(path)
        raw_docs.extend(loader.load())
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = splitter.split_documents(raw_docs)
    Milvus.from_documents(chunks, HuggingFaceEmbeddings(model_name="BAAI/bge-base-en-v1.5"),
        collection_name="BankingRAGCollection_Omnispay",
        connection_args={"host": "localhost", "port": "19530"},
        drop_old=False
    )
    st.sidebar.success("✅ Files embedded into Milvus.")

# ========= Display Past Chat ==========
for user_msg, bot_msg in st.session_state.chat_history:
    with st.chat_message("user", avatar="👤"):
        st.markdown(user_msg)
    with st.chat_message("assistant", avatar="🤖"):
        st.markdown(bot_msg)


# Always show chat input
chat_input_query = st.chat_input("Ask your banking query here (English or Arabic)...")

# Handle query from either sample buttons or chat input
query = None
if "sample_query" in st.session_state and st.session_state.sample_query:
    query = st.session_state.sample_query
    st.session_state.sample_query = None  # Clear after use
elif chat_input_query:
    query = chat_input_query

if query:
    with st.chat_message("user", avatar="👤"):
        st.markdown(query)

    progress = st.progress(0, "🌐 Translating...")
    translated_query, detected_lang = translate_query(query)

    progress.progress(20, "🧠 Classifying intent...")
    intent_classifier = load_intent_classifier()
    result = intent_classifier(translated_query)[0]
    intent = result['label'].lower()
    confidence = round(result['score'], 3)

    print(f"DEBUG: Language: {detected_lang}")
    print(f"DEBUG: Intent: {intent} | Confidence: {confidence}")

    # Prepare query for analysis
    query_lc = translated_query.lower()

    # Context-aware routing for follow-up questions
    is_followup_about_omnispay = False
    if st.session_state.chat_history and len(st.session_state.chat_history) > 0:
        recent_context = " ".join([msg for user_msg, bot_msg in st.session_state.chat_history[-2:] for msg in [user_msg, bot_msg]]).lower()
        
        # Check if this is likely a follow-up about Omnispay
        omnispay_followup_keywords = ["credit period", "fees", "charges", "how long", "validity", "process", "steps", "requirements"]
        general_banking_keywords = ["upi", "digital payment", "bank", "atm", "debit", "credit card", "banking"]
        
        has_omnispay_context = "omnispay" in recent_context
        has_followup_keywords = any(keyword in query_lc for keyword in omnispay_followup_keywords)
        is_general_banking = any(keyword in query_lc for keyword in general_banking_keywords)
        
        # Only override if:
        # 1. Omnispay was mentioned recently AND
        # 2. Current query has follow-up keywords AND
        # 3. Current query is NOT a general banking question AND
        # 4. Confidence is low
        if (has_omnispay_context and has_followup_keywords and 
            not is_general_banking and confidence < 0.5):
            is_followup_about_omnispay = True
            print(f"DEBUG: Context Override - Following up on Omnispay discussion")

    try:
        # query_lc already defined above
        transaction_keywords = ["transaction", "transactions", "recent", "statement", "history", "last", "latest", "previous", "payment", "payments", "transfer", "transfers"]
        number_keywords = ["two", "three", "four", "five", "2", "3", "4", "5", "few", "several"]
        
        is_transaction_query = any(word in query_lc for word in transaction_keywords) or \
                              (any(word in query_lc for word in number_keywords) and any(trans_word in query_lc for trans_word in ["transaction", "transactions", "payment", "payments"]))
        is_balance_query = "balance" in query_lc
        
        if intent == "label_0" or (intent != "label_1" and intent != "label_2" and (is_balance_query or is_transaction_query)):
            # ===== DYNAMIC/BANKING API PATH - DIRECT LLM =====
            print(f"DEBUG: Path - API/Dynamic (label_0) - Balance: {is_balance_query}, Transactions: {is_transaction_query}")
            progress.progress(40, "💳 Accessing account info...")
            
            # Get API data
            if is_balance_query:
                api_result = get_balance_data()
                query_type = "balance"
            else:
                api_result = get_transactions_data()
                query_type = "transactions"
            
            if not api_result["success"]:
                response = f"❌ {api_result['error']}"
                source_docs = []
            else:
                progress.progress(60, "🤖 Generating response...")
                
                # Format API context for direct LLM
                if is_balance_query:
                    api_context = f"Account: {api_result['data']['accountno']}\nBalance: ₹{api_result['data']['balance']:.2f}"
                else:
                    transactions = api_result['data']['transactions']
                    api_context = f"Account: {api_result['data']['accountno']}\nTransactions:\n"
                    for i, txn in enumerate(transactions, 1):
                        api_context += f"{i}. {txn['desc']} - ₹{abs(txn['amount'])} ({txn['type']})\n"
                
                # Call direct LLM with banking-specific prompt
                response = call_direct_llm_for_banking(
                    user_query=translated_query,
                    api_context=api_context,
                    account_no=st.session_state.accountno
                )
                source_docs = []  # No source docs for direct API calls
                
        elif intent == "label_1" or is_followup_about_omnispay:
            # ===== RAG PATH - RAG CHAIN =====
            path_msg = "RAG (label_1)" + (" - Context Override" if is_followup_about_omnispay and intent != "label_1" else "")
            print(f"DEBUG: Path - {path_msg}")
            progress.progress(60, "📚 Retrieving documents...")
            
            rag_chain = get_chain()
            result = rag_chain.invoke({"question": translated_query})
            response = result["answer"]
            source_docs = result.get("source_documents", [])
            
        else:
            # ===== GENERAL QUERIES PATH - GENERAL LLM =====
            print(f"DEBUG: Path - General (label_2)")
            progress.progress(60, "💬 Using general LLM...")
            
            general_llm = get_general_chain()
            general_prompt = f"""You are a professional banking assistant providing quick, helpful answers.

INSTRUCTIONS:
1. Give concise, easy-to-understand answers about banking topics
2. Keep responses brief but informative - avoid long explanations
3. For complex topics, provide key points in simple terms
4. If you don't know specific bank policies, suggest contacting their bank
5. Be friendly and professional

USER QUESTION: {translated_query}

Give a brief, helpful answer:"""
            
            response = general_llm.invoke(general_prompt)
            source_docs = []
            
    except Exception as e:
        response = f"❌ Error: {str(e)}"
        source_docs = []

    # Translate response if needed
    response = translate_response(response, detected_lang)

    progress.progress(100, "✅ Done")
    time.sleep(0.3)
    progress.empty()

    # Display response with streaming
    with st.chat_message("assistant", avatar="🤖"):
        stream_response(response)
        if source_docs:
            with st.expander("📄 Retrieved Context"):
                for i, doc in enumerate(source_docs):
                    st.markdown(f"**Doc {i+1}:**")
                    st.markdown(doc.page_content[:800])

    st.session_state.chat_history.append((query, response))
