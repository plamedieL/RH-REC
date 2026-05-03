import subprocess
import sys
import os
from pathlib import Path

def run_training_script(script_name):
    """Run a training script and capture output"""
    print(f"\n{'='*60}")
    print(f"Running {script_name}")
    print(f"{'='*60}")
    
    try:
        # Run the script
        result = subprocess.run([sys.executable, script_name], 
                              capture_output=True, text=True, timeout=3600)  # 1 hour timeout
        
        if result.returncode == 0:
            print(f"✅ {script_name} completed successfully!")
            print("Output:")
            print(result.stdout)
        else:
            print(f"❌ {script_name} failed with return code {result.returncode}")
            print("Error output:")
            print(result.stderr)
        
        return result.returncode == 0
        
    except subprocess.TimeoutExpired:
        print(f"⏰ {script_name} timed out after 1 hour")
        return False
    except Exception as e:
        print(f"❌ Error running {script_name}: {str(e)}")
        return False

def main():
    """Run all training scripts"""
    print("🚀 Starting all face recognition model training...")
    print("This will train VGG16, ResNet50, FaceNet, and EfficientNet models.")
    
    # Check if dataset exists
    dataset_path = "archive/lfw-deepfunneled/lfw-deepfunneled"
    if not os.path.exists(dataset_path):
        print(f"❌ Dataset path not found: {dataset_path}")
        return
    
    # Check if training scripts exist
    scripts = [
        "train_vgg16.py",
        "train_resnet50.py", 
        "train_facenet.py",
        "train_efficientnet.py"
    ]
    
    missing_scripts = [script for script in scripts if not os.path.exists(script)]
    if missing_scripts:
        print(f"❌ Missing training scripts: {missing_scripts}")
        return
    
    # Create models directory
    os.makedirs('models', exist_ok=True)
    
    # Run each training script
    results = {}
    
    for script in scripts:
        model_name = script.replace('train_', '').replace('.py', '')
        success = run_training_script(script)
        results[model_name] = success
        
        if success:
            print(f"🎉 {model_name} training completed!")
        else:
            print(f"💥 {model_name} training failed!")
    
    # Print summary
    print(f"\n{'='*60}")
    print("TRAINING SUMMARY")
    print(f"{'='*60}")
    
    successful_models = [name for name, success in results.items() if success]
    failed_models = [name for name, success in results.items() if not success]
    
    if successful_models:
        print(f"✅ Successfully trained: {', '.join(successful_models)}")
    
    if failed_models:
        print(f"❌ Failed to train: {', '.join(failed_models)}")
    
    print(f"\n📁 All models and results are saved in the 'models' directory")
    
    # Compare results if available
    print(f"\n{'='*60}")
    print("PERFORMANCE COMPARISON")
    print(f"{'='*60}")
    
    import pickle
    
    model_results = {}
    for model_name in results.keys():
        result_file = f'models/{model_name}_results.pkl'
        if os.path.exists(result_file):
            try:
                with open(result_file, 'rb') as f:
                    model_results[model_name] = pickle.load(f)
            except Exception as e:
                print(f"Error loading results for {model_name}: {e}")
    
    if model_results:
        print("\nModel Performance Comparison:")
        print("-" * 40)
        for model_name, metrics in model_results.items():
            print(f"{model_name:15s}: {metrics['test_accuracy']:.4f} accuracy")
        
        # Find best model
        best_model = max(model_results.keys(), 
                        key=lambda k: model_results[k]['test_accuracy'])
        print(f"\n🏆 Best performing model: {best_model} "
              f"({model_results[best_model]['test_accuracy']:.4f} accuracy)")
    
    print(f"\n🎉 All training processes completed!")

if __name__ == "__main__":
    main()
