#!/usr/bin/env python3
"""
SpamSense — Quick Start Script
Trains models (if not already trained) then starts the Flask server.
"""

import os
import sys
import subprocess

def main():
    print("\n" + "="*55)
    print("  ⚡ SpamSense — SMS Spam Classifier")
    print("="*55)

    backend_dir = os.path.join(os.path.dirname(__file__), 'backend')
    model_dir = os.path.join(os.path.dirname(__file__), 'models')
    results_path = os.path.join(model_dir, 'results.json')

    # Train if needed
    if not os.path.exists(results_path):
        print("\n📊 No trained models found. Starting training...\n")
        train_script = os.path.join(backend_dir, 'train_model.py')
        result = subprocess.run([sys.executable, train_script], cwd=backend_dir)
        if result.returncode != 0:
            print("\n❌ Training failed. Check error messages above.")
            sys.exit(1)
    else:
        print("\n✅ Models already trained. Skipping training.")

    # Start Flask
    print("\n🚀 Starting Flask server...")
    print("📍 Open: http://localhost:5000")
    print("🔑 Ctrl+C to stop\n")

    app_script = os.path.join(backend_dir, 'app.py')
    os.environ['FLASK_ENV'] = 'development'
    subprocess.run([sys.executable, app_script], cwd=backend_dir)


if __name__ == '__main__':
    main()
