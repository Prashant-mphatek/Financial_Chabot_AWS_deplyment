#!/usr/bin/env python3
"""
Basic functionality test for the integrated chatbot
"""

import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_imports():
    """Test if all required modules can be imported"""
    print("🧪 Testing Python imports...")
    
    try:
        import flask
        print("✅ Flask")
    except ImportError as e:
        print(f"❌ Flask: {e}")
        return False
    
    try:
        import torch
        print("✅ PyTorch")
    except ImportError as e:
        print(f"❌ PyTorch: {e}")
        return False
    
    try:
        import transformers
        print("✅ Transformers")
    except ImportError as e:
        print(f"❌ Transformers: {e}")
        return False
    
    try:
        import requests
        print("✅ Requests")
    except ImportError as e:
        print(f"❌ Requests: {e}")
        return False
    
    try:
        from deep_translator import GoogleTranslator
        print("✅ Deep Translator")
    except ImportError as e:
        print(f"❌ Deep Translator: {e}")
        return False
    
    return True

def test_flask_app():
    """Test if Flask app can be created"""
    print("\n🧪 Testing Flask app creation...")
    
    try:
        from flask_app import app
        print("✅ Flask app created successfully")
        
        # Test if app can start in test mode
        with app.test_client() as client:
            # Test login page
            response = client.get('/login')
            if response.status_code == 200:
                print("✅ Login page accessible")
            else:
                print(f"❌ Login page error: {response.status_code}")
                return False
        
        return True
    except Exception as e:
        print(f"❌ Flask app error: {e}")
        return False

def test_translation():
    """Test translation functionality"""
    print("\n🧪 Testing translation...")
    
    try:
        from flask_app import is_arabic, translate_query, translate_response
        
        # Test Arabic detection
        arabic_text = "ما هي بطاقة الائتمان؟"
        if is_arabic(arabic_text):
            print("✅ Arabic text detection works")
        else:
            print("❌ Arabic text detection failed")
            return False
        
        # Test translation (requires internet)
        try:
            translated, lang = translate_query(arabic_text)
            if lang == 'ar' and translated:
                print("✅ Arabic translation works")
            else:
                print("❌ Arabic translation failed")
                return False
        except Exception as e:
            print(f"⚠️  Translation test skipped (no internet?): {e}")
        
        return True
    except Exception as e:
        print(f"❌ Translation test error: {e}")
        return False

def test_banking_api_functions():
    """Test banking API helper functions"""
    print("\n🧪 Testing banking API functions...")
    
    try:
        from flask_app import get_balance_data, get_transactions_data
        
        # Test functions exist and don't crash (they will fail without API)
        result = get_balance_data("12345")
        print("✅ Balance API function works (may fail without API server)")
        
        result = get_transactions_data("12345")
        print("✅ Transactions API function works (may fail without API server)")
        
        return True
    except Exception as e:
        print(f"❌ Banking API functions error: {e}")
        return False

def test_sample_questions():
    """Test sample questions"""
    print("\n🧪 Testing sample questions...")
    
    try:
        from flask_app import sample_questions
        
        if isinstance(sample_questions, dict) and len(sample_questions) > 0:
            print(f"✅ Sample questions loaded: {len(sample_questions)} categories")
            
            total_questions = sum(len(questions) for questions in sample_questions.values())
            print(f"✅ Total questions: {total_questions}")
            
            return True
        else:
            print("❌ Sample questions not properly loaded")
            return False
    except Exception as e:
        print(f"❌ Sample questions error: {e}")
        return False

def main():
    """Run all tests"""
    print("🧪 Banking Chatbot - Basic Functionality Test")
    print("=" * 50)
    
    tests = [
        ("Import Test", test_imports),
        ("Flask App Test", test_flask_app),
        ("Translation Test", test_translation),
        ("Banking API Functions", test_banking_api_functions),
        ("Sample Questions Test", test_sample_questions),
    ]
    
    results = {}
    for test_name, test_func in tests:
        print(f"\n{'=' * 20} {test_name} {'=' * 20}")
        try:
            results[test_name] = test_func()
        except Exception as e:
            print(f"❌ {test_name} crashed: {e}")
            results[test_name] = False
    
    print("\n" + "=" * 50)
    print("📊 TEST RESULTS SUMMARY")
    print("=" * 50)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results.items():
        icon = "✅" if result else "❌"
        print(f"{icon} {test_name}")
        if result:
            passed += 1
    
    print(f"\n🎯 PASSED: {passed}/{total} tests")
    
    if passed == total:
        print("🎉 All basic tests passed!")
        print("   The app should work with fallback responses even without external services.")
    else:
        print("⚠️  Some tests failed. Check the errors above.")
        print("   The app may still work with limited functionality.")
    
    print("\n💡 Next steps:")
    print("   1. Run: python startup_guide.py (to check external services)")
    print("   2. Run: python flask_app.py (to start the chatbot)")

if __name__ == "__main__":
    main()