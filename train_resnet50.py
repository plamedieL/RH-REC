import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks, mixed_precision
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import cv2
import pickle
import time
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

class ResNet50FaceTrainer:
    def __init__(self, dataset_path, img_size=(224, 224), batch_size=64, max_classes=50):
        self.dataset_path = Path(dataset_path)
        self.img_size = img_size
        self.batch_size = batch_size
        self.max_classes = max_classes  # Limit classes for speed
        self.num_classes = 0
        self.class_names = []
        self.class_to_idx = {}
        
        # Enable mixed precision for 2-3x speed boost
        try:
            policy = mixed_precision.Policy('mixed_float16')
            mixed_precision.set_global_policy(policy)
            print("🚀 Mixed precision enabled - 2-3x speed boost!")
        except:
            print("Mixed precision not available, using standard precision")
        
        # Enable TensorFlow optimizations
        tf.config.optimizer.set_jit(True)  # XLA compilation
        print("🚀 XLA compilation enabled!")
        
    def load_and_preprocess_data(self):
        """Load and preprocess the dataset"""
        print("Loading and preprocessing data for ResNet50...")
        
        # Get all person folders
        person_folders = [f for f in self.dataset_path.iterdir() if f.is_dir()]
        self.class_names = sorted([f.name for f in person_folders])
        self.num_classes = len(self.class_names)
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        
        print(f"Found {self.num_classes} classes")
        
        # Load images and labels
        images = []
        labels = []
        
        for class_name in tqdm(self.class_names, desc="Loading classes"):
            class_folder = self.dataset_path / class_name
            image_files = [f for f in class_folder.iterdir() 
                          if f.suffix.lower() in ['.jpg', '.jpeg', '.png']]
            
            for img_path in image_files:
                try:
                    # Load and preprocess image
                    img = cv2.imread(str(img_path))
                    if img is not None:
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        img = cv2.resize(img, self.img_size)
                        img = img.astype(np.float32) / 255.0
                        images.append(img)
                        labels.append(self.class_to_idx[class_name])
                except Exception as e:
                    print(f"Error loading {img_path}: {e}")
        
        X = np.array(images)
        y = np.array(labels)
        
        print(f"Loaded {len(X)} images")
        print(f"Images shape: {X.shape}")
        print(f"Labels shape: {y.shape}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
        )
        
        print(f"Training set: {len(X_train)} images")
        print(f"Validation set: {len(X_val)} images")
        print(f"Test set: {len(X_test)} images")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def create_data_generators(self, validation_split=0.15):
        """Create ultra-fast data generators"""
        print("Creating ultra-fast data generators for ResNet50...")
        
        # Get all person folders and count images
        class_counts = {}
        person_folders = []
        
        for f in self.dataset_path.iterdir():
            if f.is_dir():
                image_files = [f for f in f.iterdir() 
                              if f.suffix.lower() in ['.jpg', '.jpeg', '.png']]
                count = len(image_files)
                if count >= 10:  # Only classes with at least 10 images
                    person_folders.append(f)
                    class_counts[f.name] = count
        
        # Sort by number of images and take top classes for speed
        sorted_classes = sorted(class_counts.items(), key=lambda x: x[1], reverse=True)
        top_classes = sorted_classes[:self.max_classes]
        
        self.class_names = [name for name, count in top_classes]
        self.num_classes = len(self.class_names)
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        
        total_images = sum(count for name, count in top_classes)
        
        print(f"🎯 Selected top {self.num_classes} classes from {len(person_folders)} total")
        print(f"📊 Total images: {total_images}")
        print(f"📈 Average images per class: {total_images/self.num_classes:.1f}")
        
        # Minimal augmentation for speed
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            horizontal_flip=True,  # Only fast augmentation
            validation_split=validation_split
        )
        
        train_generator = train_datagen.flow_from_directory(
            self.dataset_path,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='sparse',
            subset='training',
            shuffle=True,
            classes=self.class_names
        )
        
        validation_generator = train_datagen.flow_from_directory(
            self.dataset_path,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='sparse',
            subset='validation',
            shuffle=False,
            classes=self.class_names
        )
        
        test_datagen = ImageDataGenerator(rescale=1./255)
        test_generator = test_datagen.flow_from_directory(
            self.dataset_path,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='sparse',
            shuffle=False,
            classes=self.class_names
        )
        
        print(f"⚡ Training samples: {train_generator.samples}")
        print(f"⚡ Validation samples: {validation_generator.samples}")
        print(f"⚡ Test samples: {test_generator.samples}")
        print(f"⚡ Batch size: {self.batch_size}")
        
        return train_generator, validation_generator, test_generator
    
    def build_resnet50_model(self):
        """Build ultra-fast ResNet50 model"""
        print("Building ultra-fast ResNet50 model...")
        
        base_model = ResNet50(
            weights='imagenet',
            include_top=False,
            input_shape=(*self.img_size, 3)
        )
        
        # Freeze almost all layers for maximum speed
        for layer in base_model.layers[:-5]:
            layer.trainable = False
        
        # Ultra-light classifier for speed
        model = models.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dense(128, activation='relu'),  # Very small
            layers.Dropout(0.2),
            layers.Dense(self.num_classes, activation='softmax', dtype='float32')
        ])
        
        return model
    
    def train_model(self, epochs=20):  # Much fewer epochs for speed
        """Train ultra-fast ResNet50 model"""
        print("🚀 Starting ULTRA-FAST ResNet50 training...")
        print("=" * 60)
        
        start_time = time.time()
        
        # Create models directory
        os.makedirs('models', exist_ok=True)
        
        # Create ultra-fast data generators
        train_gen, val_gen, test_gen = self.create_data_generators()
        
        # Build ultra-fast model
        model = self.build_resnet50_model()
        model.summary()
        
        # Optimized optimizer with higher learning rate
        optimizer = optimizers.Adam(learning_rate=0.01)  # Much higher LR for speed
        
        # Compile model
        model.compile(
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Ultra-fast callbacks
        checkpoint_cb = callbacks.ModelCheckpoint(
            'models/resnet50_best.h5',
            save_best_only=True,
            monitor='val_accuracy',
            mode='max'
        )
        
        early_stopping_cb = callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=3,  # Very aggressive stopping
            restore_best_weights=True
        )
        
        reduce_lr_cb = callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=2,  # Very aggressive
            min_lr=1e-5
        )
        
        # Calculate steps
        steps_per_epoch = max(1, train_gen.samples // self.batch_size)
        validation_steps = max(1, val_gen.samples // self.batch_size)
        
        print(f"Steps per epoch: {steps_per_epoch}")
        print(f"Validation steps: {validation_steps}")
        
        # Train ultra-fast
        print("🚀 Training ultra-fast ResNet50...")
        history = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=epochs,
            steps_per_epoch=steps_per_epoch,
            validation_steps=validation_steps,
            callbacks=[checkpoint_cb, early_stopping_cb, reduce_lr_cb],
            verbose=1
        )
        
        # Save model
        model.save('models/resnet50_final.h5')
        
        # Save history
        with open('models/resnet50_history.pkl', 'wb') as f:
            pickle.dump(history.history, f)
        
        # Evaluate
        print("Evaluating ultra-fast ResNet50...")
        test_steps = max(1, test_gen.samples // self.batch_size)
        test_loss, test_acc = model.evaluate(test_gen, steps=test_steps, verbose=0)
        
        # Get predictions
        predictions = model.predict(test_gen, steps=test_steps)
        y_pred_classes = np.argmax(predictions, axis=1)
        y_true = test_gen.classes[:len(y_pred_classes)]
        
        print(f"🎯 Test Accuracy: {test_acc:.4f}")
        print(f"🎯 Test Loss: {test_loss:.4f}")
        
        # Classification report
        class_names_list = list(train_gen.class_indices.keys())
        print("\n📊 Classification Report:")
        print(classification_report(y_true, y_pred_classes, 
                               target_names=class_names_list[:10]))
        
        # Plot training history
        self.plot_training_history(history.history)
        
        # Plot confusion matrix
        self.plot_confusion_matrix(y_true, y_pred_classes, class_names_list)
        
        # Calculate training time
        end_time = time.time()
        training_time = end_time - start_time
        
        # Save results
        results = {
            'test_accuracy': test_acc,
            'test_loss': test_loss,
            'final_val_accuracy': history.history['val_accuracy'][-1],
            'final_val_loss': history.history['val_loss'][-1],
            'total_samples': train_gen.samples + val_gen.samples + test_gen.samples,
            'num_classes': self.num_classes,
            'training_time_minutes': training_time / 60,
            'epochs_trained': len(history.history['accuracy'])
        }
        
        with open('models/resnet50_results.pkl', 'wb') as f:
            pickle.dump(results, f)
        
        print(f"\n🚀 Ultra-Fast ResNet50 Training Complete!")
        print(f"⏱️  Training Time: {training_time/60:.2f} minutes")
        print(f"🎯 Test Accuracy: {test_acc:.4f}")
        print(f"📊 Epochs Trained: {len(history.history['accuracy'])}")
        print("💾 Model and results saved in 'models' directory")
        
        return model, results
    
    def plot_training_history(self, history):
        """Plot training history"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Accuracy
        ax1.plot(history['accuracy'], label='Training Accuracy')
        ax1.plot(history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('ResNet50 - Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True)
        
        # Loss
        ax2.plot(history['loss'], label='Training Loss')
        ax2.plot(history['val_loss'], label='Validation Loss')
        ax2.set_title('ResNet50 - Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig('models/resnet50_history.png')
        plt.close()
    
    def plot_confusion_matrix(self, y_true, y_pred_classes):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred_classes)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm[:20, :20], annot=True, fmt='d', cmap='Blues', 
                   xticklabels=self.class_names[:20], yticklabels=self.class_names[:20])
        plt.title('ResNet50 - Confusion Matrix (First 20 classes)')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        plt.savefig('models/resnet50_confusion_matrix.png')
        plt.close()

def main():
    # Ultra-fast configuration
    dataset_path = "archive/lfw-deepfunneled/lfw-deepfunneled"
    img_size = (224, 224)
    batch_size = 64  # Large batch for speed
    epochs = 20  # Few epochs for speed
    max_classes = 50  # Limited classes for speed
    
    # Check if dataset exists
    if not os.path.exists(dataset_path):
        print(f"❌ Dataset path not found: {dataset_path}")
        return
    
    # Check GPU
    gpu_devices = tf.config.list_physical_devices('GPU')
    if gpu_devices:
        print(f"🔥 GPU detected: {len(gpu_devices)} device(s)")
        for device in gpu_devices:
            tf.config.experimental.set_memory_growth(device, True)
    else:
        print("⚠️  No GPU detected - training will be slower")
    
    print("🚀 ULTRA-FAST TRAINING CONFIGURATION:")
    print(f"📊 Max classes: {max_classes}")
    print(f"📦 Batch size: {batch_size}")
    print(f"⏱️  Max epochs: {epochs}")
    print(f"🎯 Image size: {img_size}")
    print("=" * 60)
    
    # Create ultra-fast trainer
    trainer = ResNet50FaceTrainer(dataset_path, img_size, batch_size, max_classes)
    
    # Train ultra-fast
    try:
        model, results = trainer.train_model(epochs)
        print("\n🎉 ULTRA-FAST RESNET50 TRAINING COMPLETED!")
        print(f"⏱️  Total time: {results['training_time_minutes']:.2f} minutes")
        print(f"🎯 Accuracy: {results['test_accuracy']:.4f}")
        
    except Exception as e:
        print(f"❌ Error during training: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
