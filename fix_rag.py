#!/usr/bin/env python3
"""
RAG System Fixer - Diagnose and fix RAG-related issues
"""

import os
import sys
from pymilvus import connections, utility, Collection, DataType, FieldSchema, CollectionSchema
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_milvus import Milvus

def check_milvus_connection():
    """Check Milvus connection and collections"""
    print("🔍 Checking Milvus Connection...")
    
    try:
        # Try to connect
        connections.connect(host="localhost", port="19530")
        print("✅ Connected to Milvus")
        
        # List collections
        collections = utility.list_collections()
        print(f"📋 Available collections: {collections}")
        
        # Check for our specific collection
        target_collections = [
            "BankingRAGCollection_Omnispay_4_Aug_1",
            "BankingRAGCollection_Omnispay"
        ]
        
        found_collection = None
        for collection_name in target_collections:
            if collection_name in collections:
                found_collection = collection_name
                print(f"✅ Found target collection: {collection_name}")
                break
        
        if not found_collection:
            print("❌ Target RAG collection not found")
            print("Available collections:", collections)
            return False, None
        
        # Check collection details
        collection = Collection(found_collection)
        print(f"📊 Collection '{found_collection}' details:")
        print(f"   - Entities: {collection.num_entities}")
        print(f"   - Schema: {[field.name for field in collection.schema.fields]}")
        
        if collection.num_entities == 0:
            print("⚠️  Collection is empty - no documents indexed")
            return True, found_collection  # Collection exists but is empty
        
        return True, found_collection
        
    except Exception as e:
        print(f"❌ Milvus connection failed: {e}")
        return False, None

def check_embeddings():
    """Test embedding model"""
    print("\n🔍 Testing Embedding Model...")
    
    try:
        embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-base-en-v1.5")
        test_text = "This is a test sentence."
        test_embedding = embeddings.embed_query(test_text)
        
        print(f"✅ Embedding model works (dimension: {len(test_embedding)})")
        return True, embeddings
    except Exception as e:
        print(f"❌ Embedding model failed: {e}")
        return False, None

def create_sample_collection():
    """Create a sample collection with Omnispay data"""
    print("\n🔧 Creating sample RAG collection...")
    
    try:
        # Sample Omnispay data
        sample_data = [
            "Omnispay is a digital payment platform that allows users to make online payments securely.",
            "Omnispay offers services including bill payments, mobile recharges, and money transfers.",
            "To register on Omnispay, visit the website and follow the sign-up process.",
            "Omnispay uses advanced encryption technologies to ensure the security of your transactions.",
            "You can withdraw money from Omnispay by linking your bank account to your profile.",
            "The Super Savings Campaign of Omnispay offers special discounts and cashback rewards.",
            "Omnispay supports multiple payment methods including UPI, credit cards, and debit cards.",
            "Customer support for Omnispay is available 24/7 through chat and phone."
        ]
        
        # Test embeddings first
        success, embeddings = check_embeddings()
        if not success:
            return False
        
        # Connect to Milvus
        connections.connect(host="localhost", port="19530")
        
        # Create collection from documents
        from langchain.schema import Document
        docs = [Document(page_content=text, metadata={"source": f"omnispay_doc_{i}"}) 
                for i, text in enumerate(sample_data)]
        
        collection_name = "BankingRAGCollection_Omnispay_4_Aug_1"
        
        # Drop existing collection if it exists
        if utility.has_collection(collection_name):
            utility.drop_collection(collection_name)
            print(f"🗑️  Dropped existing collection: {collection_name}")
        
        # Create new collection
        vectorstore = Milvus.from_documents(
            docs,
            embeddings,
            collection_name=collection_name,
            connection_args={"host": "localhost", "port": "19530"}
        )
        
        print(f"✅ Created collection '{collection_name}' with {len(sample_data)} documents")
        return True
        
    except Exception as e:
        print(f"❌ Failed to create sample collection: {e}")
        return False

def test_rag_query():
    """Test RAG query functionality"""
    print("\n🧪 Testing RAG Query...")
    
    try:
        embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-base-en-v1.5")
        connections.connect(host="localhost", port="19530")
        
        collection_name = "BankingRAGCollection_Omnispay_4_Aug_1"
        if not utility.has_collection(collection_name):
            print(f"❌ Collection {collection_name} not found")
            return False
        
        # Create retriever
        vectorstore = Milvus(
            embedding_function=embeddings,
            collection_name=collection_name,
            connection_args={"host": "localhost", "port": "19530"}
        )
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
        
        # Test retrieval
        test_query = "What is Omnispay?"
        docs = retriever.get_relevant_documents(test_query)
        
        print(f"✅ Retrieved {len(docs)} documents for query: '{test_query}'")
        for i, doc in enumerate(docs):
            print(f"   Doc {i+1}: {doc.page_content[:100]}...")
        
        return True
        
    except Exception as e:
        print(f"❌ RAG query test failed: {e}")
        return False

def main():
    """Main RAG fixer"""
    print("🔧 RAG System Diagnostic & Fixer")
    print("=" * 50)
    
    # Check Milvus
    milvus_ok, collection_name = check_milvus_connection()
    
    if not milvus_ok:
        print("\n❌ Cannot proceed - Milvus is not accessible")
        print("   Please start Milvus first")
        return
    
    # Check embeddings
    embeddings_ok, _ = check_embeddings()
    
    if not embeddings_ok:
        print("\n❌ Cannot proceed - Embedding model failed")
        return
    
    # If collection doesn't exist or is empty, create sample data
    if not collection_name:
        print("\n🔧 No RAG collection found. Creating sample collection...")
        if create_sample_collection():
            print("✅ Sample collection created")
        else:
            print("❌ Failed to create sample collection")
            return
    else:
        # Collection exists, check if it has data
        try:
            collection = Collection(collection_name)
            if collection.num_entities == 0:
                print(f"\n⚠️  Collection '{collection_name}' is empty")
                create_choice = input("Create sample data? (y/n): ").lower()
                if create_choice == 'y':
                    if create_sample_collection():
                        print("✅ Sample collection created")
                    else:
                        print("❌ Failed to create sample collection")
                        return
        except Exception as e:
            print(f"❌ Error checking collection: {e}")
            return
    
    # Test RAG functionality
    if test_rag_query():
        print("\n🎉 RAG system is working!")
        print("   Try asking 'What is Omnispay?' in your chatbot now")
    else:
        print("\n❌ RAG system still has issues")
        print("   Check the errors above")

if __name__ == "__main__":
    main()