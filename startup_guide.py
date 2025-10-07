#!/usr/bin/env python3
"""
Banking Chatbot - Service Startup Guide and Checker
This script helps you check and start the required services
"""

import subprocess
import requests
import time
import sys
import socket

def check_port(host, port):
    """Check if a port is open"""
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(2)
        result = sock.connect_ex((host, port))
        sock.close()
        return result == 0
    except:
        return False

def check_banking_api():
    """Check if banking API is running"""
    print("🏦 Checking Banking API (localhost:8082)...")
    if check_port('localhost', 8082):
        try:
            response = requests.get('http://localhost:8082/balance?accountno=12345', timeout=5)
            if response.status_code == 200:
                print("✅ Banking API is running and accessible")
                return True
            else:
                print("❌ Banking API is running but not responding correctly")
                return False
        except:
            print("❌ Banking API port is open but service is not responding")
            return False
    else:
        print("❌ Banking API is not running on port 8082")
        print("   To start: python api.py")
        return False

def check_ollama():
    """Check if Ollama is running"""
    print("\n🦙 Checking Ollama (localhost:11434)...")
    if check_port('localhost', 11434):
        try:
            response = requests.get('http://localhost:11434/api/tags', timeout=5)
            if response.status_code == 200:
                models = response.json()
                print("✅ Ollama is running")
                
                # Check if llama3.2 is installed
                model_names = [model['name'] for model in models.get('models', [])]
                if any('llama3.2' in name for name in model_names):
                    print("✅ llama3.2 model is available")
                    return True
                else:
                    print("⚠️  llama3.2 model not found")
                    print("   To install: ollama pull llama3.2")
                    return False
            else:
                print("❌ Ollama is running but not responding correctly")
                return False
        except:
            print("❌ Ollama port is open but service is not responding")
            return False
    else:
        print("❌ Ollama is not running on port 11434")
        print("   To start: ollama serve")
        print("   To install model: ollama pull llama3.2")
        return False

def check_milvus():
    """Check if Milvus is running"""
    print("\n🗄️  Checking Milvus (localhost:19530)...")
    if check_port('localhost', 19530):
        print("✅ Milvus appears to be running on port 19530")
        return True
    else:
        print("❌ Milvus is not running on port 19530")
        print("   Please start Milvus according to your installation method")
        return False

def check_python_dependencies():
    """Check if required Python packages are installed"""
    print("\n🐍 Checking Python Dependencies...")
    required_packages = [
        'flask', 'torch', 'transformers', 'requests', 
        'langchain', 'pymilvus', 'deep_translator'
    ]
    
    missing = []
    for package in required_packages:
        try:
            __import__(package)
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package}")
            missing.append(package)
    
    if missing:
        print(f"\n⚠️  Missing packages: {', '.join(missing)}")
        print("   To install: pip install -r requirements.txt")
        return False
    else:
        print("✅ All required packages are installed")
        return True

def main():
    """Main service checker"""
    print("🚀 Banking Chatbot - Service Status Check")
    print("=" * 50)
    
    services = {
        'Python Dependencies': check_python_dependencies(),
        'Banking API': check_banking_api(),
        'Ollama': check_ollama(),
        'Milvus': check_milvus()
    }
    
    print("\n" + "=" * 50)
    print("📊 SERVICE STATUS SUMMARY")
    print("=" * 50)
    
    all_ready = True
    for service, status in services.items():
        icon = "✅" if status else "❌"
        print(f"{icon} {service}")
        if not status:
            all_ready = False
    
    print("\n" + "=" * 50)
    
    if all_ready:
        print("🎉 All services are ready!")
        print("   You can now run: python flask_app.py")
    else:
        print("⚠️  Some services need attention before starting the chatbot.")
        print("\n🔧 QUICK START COMMANDS:")
        print("   1. Install dependencies: pip install -r requirements.txt")
        print("   2. Start Banking API: python api.py")
        print("   3. Start Ollama: ollama serve")
        print("   4. Install Ollama model: ollama pull llama3.2")
        print("   5. Start Milvus (see Milvus docs)")
        print("   6. Run chatbot: python flask_app.py")
    
    print("\n💡 Note: The chatbot will work with fallback responses even if Ollama/Milvus are down.")

if __name__ == "__main__":
    main()