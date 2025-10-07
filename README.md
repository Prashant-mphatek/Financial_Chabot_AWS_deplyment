# Banking Chatbot - Integrated Flask Application

This is an integrated banking chatbot application that combines the sophisticated backend logic from the original Chatbot_code with the professional frontend UI from the omni folder.

## Features

### ✨ Complete Integration
- **Professional UI**: Modern, responsive chat interface with Material Design elements
- **Advanced Backend**: Intent classification, RAG (Retrieval Augmented Generation), and dynamic banking APIs
- **Multi-language Support**: English and Arabic language support with automatic translation
- **Secure Authentication**: Session-based login system with demo credentials

### 🏦 Banking Features
- **Account Balance**: Real-time balance inquiries
- **Transaction History**: Recent transaction details with smart filtering
- **Intent Classification**: Automatically routes queries to appropriate handlers
- **Banking API Integration**: Real account data through RESTful APIs

### 🤖 AI Features
- **RAG System**: Knowledge retrieval from uploaded documents using Milvus vector database
- **Intent Classification**: Smart query routing using trained transformer models
- **General Banking Assistant**: Comprehensive banking knowledge responses
- **Context-Aware**: Maintains conversation context and handles follow-up questions

### 📂 File Management
- **Document Upload**: Support for .txt, .pdf, .docx, .xlsx files
- **Automatic Processing**: Documents are automatically chunked and embedded into vector database
- **Enhanced Responses**: AI uses uploaded documents to provide more accurate answers

## Prerequisites

1. **Python 3.8+** installed
2. **Milvus Database** running on localhost:19530
3. **Ollama** with llama3.2 model installed
4. **Banking API** running on localhost:8082

## Installation & Setup

### 1. Install Dependencies
```bash
cd Chatbot_code
pip install -r requirements.txt
```

### 2. Start Required Services

**Start Banking API:**
```bash
python api.py
```

**Start Milvus:**
Follow Milvus installation instructions for your system.

**Ensure Ollama is running:**
```bash
ollama serve
ollama pull llama3.2
```

### 3. Run the Application
```bash
python flask_app.py
```

The application will start on `http://localhost:5000`

## Usage

### 1. Login
Use one of the demo credentials:
- Account: `12345`, Password: `pass123`
- Account: `67890`, Password: `pass678`
- Account: `11111`, Password: `pass111`

### 2. Chat Interface
- Click the chat bubble icon to open the chatbot
- Use sample questions or type your own queries
- Supports both English and Arabic languages

### 3. File Upload
- Upload knowledge documents (.txt, .pdf, .docx, .xlsx)
- Files are automatically processed and integrated into the AI system
- Enhanced responses based on uploaded content

### 4. Features Available
- Account balance inquiries
- Transaction history
- Omnispay information
- General banking questions
- Document-based Q&A

## API Endpoints

- `GET /` - Main chat interface (requires login)
- `POST /login` - User authentication
- `GET /logout` - Session logout
- `POST /chat` - Chat message processing
- `GET /static_questions` - Get sample questions
- `POST /upload` - File upload for knowledge base

## Architecture

### Intent Classification System
1. **Label_0**: Dynamic/Banking queries → Direct API calls
2. **Label_1**: RAG queries → Vector database retrieval
3. **Label_2**: General queries → General LLM responses

### Model Components
- **Intent Classifier**: Transformer-based classification model
- **Embedding Model**: BAAI/bge-base-en-v1.5 for document embeddings
- **LLM**: Ollama llama3.2 with different temperature settings
- **Vector Database**: Milvus for semantic search

### File Processing
- Automatic document loading and chunking
- Vector embedding generation
- Milvus database integration
- Real-time knowledge base updates

## Customization

### Adding New Sample Questions
Edit the `sample_questions` dictionary in `flask_app.py`:

```python
sample_questions = {
    "Category Name": [
        "Sample question 1",
        "Sample question 2"
    ]
}
```

### Modifying Intent Classification
Update the intent handling logic in the `/chat` route to add new categories or modify routing logic.

### UI Customization
- Modify `templates/pages-faq.html` for HTML structure
- Update `static/` folder for CSS, JS, and assets
- Customize chat interface styling and behavior

## Troubleshooting

### Common Issues

**1. Model Loading Errors**
- Ensure the `intent_classifier_model` folder exists
- Check that all model files are present and accessible

**2. Milvus Connection Issues**
- Verify Milvus is running on localhost:19530
- Check database permissions and collection access

**3. Ollama Model Issues**
- Ensure llama3.2 model is downloaded: `ollama pull llama3.2`
- Check Ollama service is running: `ollama serve`

**4. Banking API Errors**
- Start the banking API: `python api.py`
- Verify API is accessible on localhost:8082

**5. File Upload Issues**
- Check file permissions in `temp_uploads` directory
- Ensure supported file formats (.txt, .pdf, .docx, .xlsx)

## Development

### Project Structure
```
Chatbot_code/
├── flask_app.py          # Main Flask application
├── api.py               # Banking API server
├── templates/           # HTML templates
│   ├── pages-faq.html   # Main chat interface
│   └── login.html       # Login page
├── static/              # Static assets (CSS, JS, images)
├── intent_classifier_model/  # AI model files
├── temp_uploads/        # File upload directory
└── requirements.txt     # Python dependencies
```

### Adding New Features
1. Add new routes in `flask_app.py`
2. Update frontend JavaScript for new functionality
3. Modify HTML templates as needed
4. Test with different user scenarios

## Security Notes

- Uses session-based authentication
- File uploads are validated and secured
- SQL injection protection in banking API
- CORS enabled for development (disable in production)

## Production Deployment

1. Set a strong `secret_key` in Flask app
2. Configure proper database connections
3. Set up SSL/HTTPS
4. Use production WSGI server (gunicorn, uwsgi)
5. Implement proper logging and monitoring
6. Review and harden security settings

## Support

For issues or questions:
1. Check the troubleshooting section
2. Review logs for error messages
3. Ensure all prerequisites are properly installed and running