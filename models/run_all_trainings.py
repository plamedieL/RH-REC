"""
=============================================================================
MAIN TRAINING ORCHESTRATOR SCRIPT
=============================================================================
Description: Run all face recognition training scripts sequentially
Author: AI Assistant
Date: 2024
Models: VGG16, ResNet50, Custom CNN
=============================================================================
"""

import os
import sys
import subprocess
import time
from pathlib import Path
import pickle

class TrainingOrchestrator:
    """Main orchestrator for running all training scripts"""
    
    def __init__(self):
        self.training_scripts = [
            {
                'name': 'VGG16',
                'script': 'vgg16_training.py',
                'description': 'VGG16 with transfer learning'
            },
            {
                'name': 'ResNet50',
                'script': 'resnet50_training.py',
                'description': 'ResNet50 with transfer learning'
            },
            {
                'name': 'Custom CNN',
                'script': 'cnn_training.py',
                'description': 'Custom CNN architecture'
            }
        ]
        
        self.results = {}
        self.start_time = time.time()
        
    def check_prerequisites(self):
        """Check if all required files exist"""
        print("🔍 CHECKING PREREQUISITES")
        print("=" * 50)
        
        # Check dataset
        dataset_path = Path("archive/lfw-deepfunneled/lfw-deepfunneled")
        if not dataset_path.exists():
            print(f"❌ Dataset not found: {dataset_path}")
            return False
        
        print(f"✓ Dataset found: {dataset_path}")
        
        # Check training scripts
        for script_info in self.training_scripts:
            script_path = Path(script_info['script'])
            if not script_path.exists():
                print(f"❌ Script not found: {script_path}")
                return False
            print(f"✓ Script found: {script_path}")
        
        # Check requirements
        requirements_path = Path("requirements.txt")
        if not requirements_path.exists():
            print(f"❌ Requirements file not found: {requirements_path}")
            return False
        print(f"✓ Requirements file found: {requirements_path}")
        
        print("\n✅ All prerequisites checked successfully!")
        return True
    
    def install_requirements(self):
        """Install required packages"""
        print("\n📦 INSTALLING REQUIREMENTS")
        print("=" * 50)
        
        try:
            result = subprocess.run([
                sys.executable, "-m", "pip", "install", "-r", "requirements.txt"
            ], capture_output=True, text=True, check=True)
            
            print("✅ Requirements installed successfully!")
            return True
            
        except subprocess.CalledProcessError as e:
            print(f"❌ Error installing requirements: {e}")
            print(f"Error output: {e.stderr}")
            return False
    
    def run_training_script(self, script_info):
        """Run a single training script"""
        script_name = script_info['name']
        script_file = script_info['script']
        description = script_info['description']
        
        print(f"\n🚀 STARTING {script_name.upper()} TRAINING")
        print("=" * 50)
        print(f"Description: {description}")
        print(f"Script: {script_file}")
        print(f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 50)
        
        script_start_time = time.time()
        
        try:
            # Run the training script
            result = subprocess.run([
                sys.executable, script_file
            ], capture_output=True, text=True, timeout=3600)  # 1 hour timeout
            
            script_end_time = time.time()
            script_duration = script_end_time - script_start_time
            
            if result.returncode == 0:
                print(f"\n✅ {script_name} training completed successfully!")
                print(f"⏱️ Duration: {script_duration:.2f} seconds")
                
                # Try to load results if available
                results_file = Path(f"results/{script_name.lower().replace(' ', '_')}_results.pkl")
                if results_file.exists():
                    try:
                        with open(results_file, 'rb') as f:
                            script_results = pickle.load(f)
                        self.results[script_name] = script_results
                        print(f"📊 Test Accuracy: {script_results.get('test_accuracy', 'N/A'):.4f}")
                        print(f"📉 Test Loss: {script_results.get('test_loss', 'N/A'):.4f}")
                    except Exception as e:
                        print(f"⚠️ Could not load results: {e}")
                
                return True
                
            else:
                print(f"\n❌ {script_name} training failed!")
                print(f"⏱️ Duration: {script_duration:.2f} seconds")
                print(f"Error output: {result.stderr}")
                return False
                
        except subprocess.TimeoutExpired:
            print(f"\n⏰ {script_name} training timed out after 1 hour!")
            return False
            
        except Exception as e:
            print(f"\n💥 Unexpected error during {script_name} training: {e}")
            return False
    
    def generate_summary_report(self):
        """Generate a summary report of all trainings"""
        print("\n" + "=" * 60)
        print("📊 TRAINING SUMMARY REPORT")
        print("=" * 60)
        
        total_time = time.time() - self.start_time
        
        print(f"Total training time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
        print(f"Models trained: {len(self.training_scripts)}")
        print(f"Successful trainings: {len(self.results)}")
        print()
        
        if self.results:
            print("Model Performance Comparison:")
            print("-" * 40)
            
            # Sort by test accuracy
            sorted_results = sorted(
                self.results.items(), 
                key=lambda x: x[1].get('test_accuracy', 0), 
                reverse=True
            )
            
            for i, (model_name, results) in enumerate(sorted_results, 1):
                test_acc = results.get('test_accuracy', 0)
                test_loss = results.get('test_loss', 0)
                val_acc = results.get('final_val_accuracy', 0)
                
                print(f"{i}. {model_name}:")
                print(f"   Test Accuracy: {test_acc:.4f}")
                print(f"   Test Loss: {test_loss:.4f}")
                print(f"   Val Accuracy: {val_acc:.4f}")
                print()
            
            # Best model
            best_model = sorted_results[0][0]
            best_accuracy = sorted_results[0][1].get('test_accuracy', 0)
            print(f"🏆 Best performing model: {best_model} with accuracy {best_accuracy:.4f}")
        
        # Save summary
        summary = {
            'total_training_time': total_time,
            'models_trained': len(self.training_scripts),
            'successful_trainings': len(self.results),
            'results': self.results
        }
        
        os.makedirs('results', exist_ok=True)
        with open('results/training_summary.pkl', 'wb') as f:
            pickle.dump(summary, f)
        
        print(f"\n📁 Summary report saved to: results/training_summary.pkl")
    
    def run_all_trainings(self):
        """Run all training scripts"""
        print("🎯 FACE RECOGNITION TRAINING ORCHESTRATOR")
        print("=" * 60)
        print("This script will run all face recognition training models:")
        for script in self.training_scripts:
            print(f"  • {script['name']}: {script['description']}")
        print("=" * 60)
        
        # Check prerequisites
        if not self.check_prerequisites():
            print("\n❌ Prerequisites check failed. Please fix issues and try again.")
            return False
        
        # Install requirements
        print("\n📋 Do you want to install/update requirements? (y/n): ", end="")
        user_input = input().strip().lower()
        
        if user_input == 'y' or user_input == 'yes':
            if not self.install_requirements():
                print("\n❌ Failed to install requirements.")
                return False
        
        # Run training scripts
        successful_trainings = 0
        
        for script_info in self.training_scripts:
            if self.run_training_script(script_info):
                successful_trainings += 1
            
            # Ask if user wants to continue
            if successful_trainings < len(self.training_scripts):
                print(f"\n📋 Continue with next training? (y/n): ", end="")
                user_input = input().strip().lower()
                if user_input not in ['y', 'yes']:
                    print("⏹️ Training stopped by user.")
                    break
        
        # Generate summary
        self.generate_summary_report()
        
        # Final message
        if successful_trainings == len(self.training_scripts):
            print(f"\n🎉 All {successful_trainings} training scripts completed successfully!")
        else:
            print(f"\n⚠️ {successful_trainings}/{len(self.training_scripts)} training scripts completed.")
        
        return successful_trainings > 0

def main():
    """Main function"""
    orchestrator = TrainingOrchestrator()
    success = orchestrator.run_all_trainings()
    
    if success:
        print("\n✨ Training orchestration completed successfully!")
    else:
        print("\n💥 Training orchestration failed!")

if __name__ == "__main__":
    main()
