"""
=============================================================================
CNN FACE RECOGNITION TRAINING SCRIPT
=============================================================================
Description: Train Custom CNN model with transfer learning for face recognition
Author: AI Assistant
Date: 2024
Dataset: LFW with minimum 10 images per person
=============================================================================
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import cv2
import pickle
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

class Config:
    """Configuration class for training parameters"""
    def __init__(self):
        self.DATASET_PATH = "data/lfw-deepfunneled/lfw-deepfunneled"
        self.IMG_SIZE = (224, 224)
        self.BATCH_SIZE = 32
        self.EPOCHS = 50
        self.LEARNING_RATE = 0.0001
        self.TEST_SIZE = 0.2
        self.VAL_SIZE = 0.2
        self.RANDOM_STATE = 42
        self.PATIENCE = 10
        self.MODELS_DIR = "models"
        self.RESULTS_DIR = "results"

class DataLoader:
    """Handle data loading and preprocessing"""
    def __init__(self, config):
        self.config = config
        self.dataset_path = Path(config.DATASET_PATH)
        self.class_names = []
        self.class_to_idx = {}
        
    def load_data(self):
        """Load and preprocess the dataset"""
        print("=" * 60)
        print("LOADING AND PREPROCESSING DATA")
        print("=" * 60)
        
        # Get all person folders
        person_folders = [f for f in self.dataset_path.iterdir() if f.is_dir()]
        self.class_names = sorted([f.name for f in person_folders])
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        num_classes = len(self.class_names)
        
        print(f"✓ Found {num_classes} classes")
        print(f"✓ Dataset path: {self.dataset_path}")
        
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
                        img = cv2.resize(img, self.config.IMG_SIZE)
                        img = img.astype(np.float32) / 255.0
                        images.append(img)
                        labels.append(self.class_to_idx[class_name])
                except Exception as e:
                    print(f"⚠️ Error loading {img_path}: {e}")
        
        X = np.array(images)
        y = np.array(labels)
        
        print(f"✓ Loaded {len(X)} images")
        print(f"✓ Images shape: {X.shape}")
        print(f"✓ Labels shape: {y.shape}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.config.TEST_SIZE, 
            random_state=self.config.RANDOM_STATE, stratify=y
        )
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=self.config.VAL_SIZE, 
            random_state=self.config.RANDOM_STATE, stratify=y_train
        )
        
        print(f"✓ Training set: {len(X_train)} images")
        print(f"✓ Validation set: {len(X_val)} images")
        print(f"✓ Test set: {len(X_test)} images")
        
        return X_train, X_val, X_test, y_train, y_val, y_test, num_classes

class DataGenerator:
    """Handle data generation with augmentation"""
    def __init__(self, config):
        self.config = config
        
    def create_generators(self, X_train, X_val, X_test, y_train, y_val, y_test):
        """Create data generators with augmentation"""
        print("\n" + "=" * 60)
        print("CREATING DATA GENERATORS")
        print("=" * 60)
        
        # Training data generator with augmentation
        train_datagen = ImageDataGenerator(
            rotation_range=20,
            width_shift_range=0.15,
            height_shift_range=0.15,
            horizontal_flip=True,
            brightness_range=[0.7, 1.3],
            zoom_range=0.15,
            shear_range=0.1,
            fill_mode='nearest'
        )
        
        # Validation and test generators (no augmentation)
        val_datagen = ImageDataGenerator()
        test_datagen = ImageDataGenerator()
        
        train_generator = train_datagen.flow(
            X_train, y_train, 
            batch_size=self.config.BATCH_SIZE, 
            shuffle=True
        )
        
        val_generator = val_datagen.flow(
            X_val, y_val, 
            batch_size=self.config.BATCH_SIZE, 
            shuffle=False
        )
        
        test_generator = test_datagen.flow(
            X_test, y_test, 
            batch_size=self.config.BATCH_SIZE, 
            shuffle=False
        )
        
        print("✓ Data generators created successfully")
        print(f"✓ Training augmentation enabled")
        print(f"✓ Batch size: {self.config.BATCH_SIZE}")
        
        return train_generator, val_generator, test_generator

class ModelBuilder:
    """Handle CNN model construction"""
    def __init__(self, config):
        self.config = config
        
    def build_custom_cnn_model(self, num_classes):
        """Build Custom CNN model with transfer learning"""
        print("\n" + "=" * 60)
        print("BUILDING CUSTOM CNN MODEL")
        print("=" * 60)
        
        # Option 1: Custom CNN from scratch with transfer learning concepts
        model = models.Sequential([
            # First convolutional block
            layers.Conv2D(64, (3, 3), activation='relu', padding='same', 
                         input_shape=(*self.config.IMG_SIZE, 3), name='conv1_1'),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same', name='conv1_2'),
            layers.BatchNormalization(name='bn1'),
            layers.MaxPooling2D((2, 2), name='pool1'),
            layers.Dropout(0.25, name='dropout1'),
            
            # Second convolutional block
            layers.Conv2D(128, (3, 3), activation='relu', padding='same', name='conv2_1'),
            layers.Conv2D(128, (3, 3), activation='relu', padding='same', name='conv2_2'),
            layers.BatchNormalization(name='bn2'),
            layers.MaxPooling2D((2, 2), name='pool2'),
            layers.Dropout(0.25, name='dropout2'),
            
            # Third convolutional block
            layers.Conv2D(256, (3, 3), activation='relu', padding='same', name='conv3_1'),
            layers.Conv2D(256, (3, 3), activation='relu', padding='same', name='conv3_2'),
            layers.Conv2D(256, (3, 3), activation='relu', padding='same', name='conv3_3'),
            layers.BatchNormalization(name='bn3'),
            layers.MaxPooling2D((2, 2), name='pool3'),
            layers.Dropout(0.3, name='dropout3'),
            
            # Fourth convolutional block
            layers.Conv2D(512, (3, 3), activation='relu', padding='same', name='conv4_1'),
            layers.Conv2D(512, (3, 3), activation='relu', padding='same', name='conv4_2'),
            layers.BatchNormalization(name='bn4'),
            layers.MaxPooling2D((2, 2), name='pool4'),
            layers.Dropout(0.3, name='dropout4'),
            
            # Global average pooling
            layers.GlobalAveragePooling2D(name='gap'),
            
            # Dense layers
            layers.Dense(1024, activation='relu', name='fc1'),
            layers.BatchNormalization(name='bn_fc1'),
            layers.Dropout(0.5, name='dropout_fc1'),
            
            layers.Dense(512, activation='relu', name='fc2'),
            layers.BatchNormalization(name='bn_fc2'),
            layers.Dropout(0.3, name='dropout_fc2'),
            
            # Output layer
            layers.Dense(num_classes, activation='softmax', name='predictions')
        ])
        
        print(f"✓ Built custom CNN architecture for {num_classes} classes")
        print("✓ Architecture: 4 Conv blocks + Dense layers")
        print("✓ Features: Batch Normalization, Dropout, Global Average Pooling")
        
        return model
    
    def build_mobilenetv2_model(self, num_classes):
        """Build MobileNetV2 model with transfer learning (Alternative CNN)"""
        print("\n" + "=" * 60)
        print("BUILDING MOBILENETV2 MODEL (Alternative CNN)")
        print("=" * 60)
        
        # Load pre-trained MobileNetV2 model
        base_model = MobileNetV2(
            weights='imagenet',
            include_top=False,
            input_shape=(*self.config.IMG_SIZE, 3),
            alpha=1.0  # Width multiplier
        )
        
        print("✓ Loaded pre-trained MobileNetV2 model")
        
        # Freeze early layers for transfer learning
        for layer in base_model.layers[:-20]:
            layer.trainable = False
        
        print("✓ Frozen early layers (transfer learning)")
        
        # Build custom classification head
        model = models.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(name='gap'),
            layers.Dense(512, activation='relu', name='fc1'),
            layers.Dropout(0.5, name='dropout1'),
            layers.Dense(256, activation='relu', name='fc2'),
            layers.Dropout(0.3, name='dropout2'),
            layers.Dense(num_classes, activation='softmax', name='predictions')
        ])
        
        print(f"✓ Added custom classification head for {num_classes} classes")
        
        return model

class CallbackManager:
    """Manage training callbacks"""
    def __init__(self, config):
        self.config = config
        
    def create_callbacks(self, model_name):
        """Create training callbacks"""
        # Create directories
        os.makedirs(self.config.MODELS_DIR, exist_ok=True)
        os.makedirs(self.config.RESULTS_DIR, exist_ok=True)
        
        # Model checkpoint callback
        checkpoint_cb = callbacks.ModelCheckpoint(
            f'{self.config.MODELS_DIR}/{model_name}_best.h5',
            save_best_only=True,
            monitor='val_accuracy',
            mode='max',
            verbose=1
        )
        
        # Early stopping callback
        early_stopping_cb = callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=self.config.PATIENCE,
            restore_best_weights=True,
            verbose=1
        )
        
        # Learning rate reduction callback
        reduce_lr_cb = callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
        
        # CSV logger callback
        csv_logger_cb = callbacks.CSVLogger(
            f'{self.config.RESULTS_DIR}/{model_name}_training_log.csv',
            append=True
        )
        
        return [checkpoint_cb, early_stopping_cb, reduce_lr_cb, csv_logger_cb]

class ModelTrainer:
    """Handle model training"""
    def __init__(self, config):
        self.config = config
        
    def compile_model(self, model):
        """Compile the model"""
        model.compile(
            optimizer=optimizers.Adam(learning_rate=self.config.LEARNING_RATE),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        return model
        
    def train_model(self, model, train_generator, val_generator, callbacks_list):
        """Train the model"""
        print("\n" + "=" * 60)
        print("TRAINING CNN MODEL")
        print("=" * 60)
        
        history = model.fit(
            train_generator,
            validation_data=val_generator,
            epochs=self.config.EPOCHS,
            callbacks=callbacks_list,
            verbose=1
        )
        
        return history

class ModelEvaluator:
    """Handle model evaluation"""
    def __init__(self, config, class_names):
        self.config = config
        self.class_names = class_names
        
    def evaluate_model(self, model, test_generator, y_test):
        """Evaluate the model"""
        print("\n" + "=" * 60)
        print("EVALUATING MODEL")
        print("=" * 60)
        
        # Get predictions
        y_pred = model.predict(test_generator)
        y_pred_classes = np.argmax(y_pred, axis=1)
        
        # Get test metrics
        test_loss, test_acc = model.evaluate(test_generator, verbose=0)
        
        print(f"✓ Test Accuracy: {test_acc:.4f}")
        print(f"✓ Test Loss: {test_loss:.4f}")
        
        # Classification report
        print("\nCLASSIFICATION REPORT (First 10 classes):")
        print("-" * 40)
        print(classification_report(
            y_test, y_pred_classes, 
            target_names=self.class_names[:10],
            digits=4
        ))
        
        return test_acc, test_loss, y_pred_classes

class Visualizer:
    """Handle visualization of results"""
    def __init__(self, config):
        self.config = config
        
    def plot_training_history(self, history, model_name):
        """Plot training history"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Accuracy plot
        ax1.plot(history['accuracy'], label='Training Accuracy', linewidth=2)
        ax1.plot(history['val_accuracy'], label='Validation Accuracy', linewidth=2)
        ax1.set_title(f'{model_name} - Accuracy', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Accuracy', fontsize=12)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Loss plot
        ax2.plot(history['loss'], label='Training Loss', linewidth=2)
        ax2.plot(history['val_loss'], label='Validation Loss', linewidth=2)
        ax2.set_title(f'{model_name} - Loss', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Loss', fontsize=12)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{self.config.RESULTS_DIR}/{model_name}_history.png', 
                    dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Training history plot saved")
        
    def plot_confusion_matrix(self, y_true, y_pred_classes, model_name):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred_classes)
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm[:20, :20], annot=True, fmt='d', cmap='Blues', 
                   xticklabels=self.class_names[:20], 
                   yticklabels=self.class_names[:20],
                   cbar_kws={'label': 'Count'})
        plt.title(f'{model_name} - Confusion Matrix (First 20 classes)', 
                 fontsize=14, fontweight='bold')
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        plt.tight_layout()
        plt.savefig(f'{self.config.RESULTS_DIR}/{model_name}_confusion_matrix.png', 
                    dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Confusion matrix plot saved")

class CNNTrainer:
    """Main CNN training class"""
    def __init__(self, model_type='custom'):
        self.config = Config()
        self.data_loader = DataLoader(self.config)
        self.data_generator = DataGenerator(self.config)
        self.model_builder = ModelBuilder(self.config)
        self.callback_manager = CallbackManager(self.config)
        self.trainer = ModelTrainer(self.config)
        self.visualizer = Visualizer(self.config)
        self.model_type = model_type
        
    def run_training(self):
        """Run complete training pipeline"""
        print(f"🚀 STARTING {self.model_type.upper()} CNN FACE RECOGNITION TRAINING")
        print("=" * 60)
        
        try:
            # Load data
            X_train, X_val, X_test, y_train, y_val, y_test, num_classes = self.data_loader.load_data()
            
            # Create data generators
            train_gen, val_gen, test_gen = self.data_generator.create_generators(
                X_train, X_val, X_test, y_train, y_val, y_test
            )
            
            # Build model
            if self.model_type == 'custom':
                model = self.model_builder.build_custom_cnn_model(num_classes)
                model_name = 'custom_cnn'
            elif self.model_type == 'mobilenet':
                model = self.model_builder.build_mobilenetv2_model(num_classes)
                model_name = 'mobilenetv2'
            else:
                raise ValueError("model_type must be 'custom' or 'mobilenet'")
            
            model.summary()
            
            # Compile model
            model = self.trainer.compile_model(model)
            
            # Create callbacks
            callbacks_list = self.callback_manager.create_callbacks(model_name)
            
            # Train model
            history = self.trainer.train_model(model, train_gen, val_gen, callbacks_list)
            
            # Save model
            model.save(f'{self.config.MODELS_DIR}/{model_name}_final.h5')
            print(f"✓ Final model saved")
            
            # Save training history
            with open(f'{self.config.RESULTS_DIR}/{model_name}_history.pkl', 'wb') as f:
                pickle.dump(history.history, f)
            print(f"✓ Training history saved")
            
            # Evaluate model
            evaluator = ModelEvaluator(self.config, self.data_loader.class_names)
            test_acc, test_loss, y_pred_classes = evaluator.evaluate_model(model, test_gen, y_test)
            
            # Visualize results
            self.visualizer.plot_training_history(history.history, model_name)
            self.visualizer.class_names = self.data_loader.class_names
            self.visualizer.plot_confusion_matrix(y_test, y_pred_classes, model_name)
            
            # Save results
            results = {
                'test_accuracy': float(test_acc),
                'test_loss': float(test_loss),
                'final_val_accuracy': float(history.history['val_accuracy'][-1]),
                'final_val_loss': float(history.history['val_loss'][-1]),
                'num_classes': num_classes,
                'training_samples': len(X_train),
                'validation_samples': len(X_val),
                'test_samples': len(X_test),
                'model_type': self.model_type
            }
            
            with open(f'{self.config.RESULTS_DIR}/{model_name}_results.pkl', 'wb') as f:
                pickle.dump(results, f)
            
            print("\n" + "=" * 60)
            print(f"🎉 {model_name.upper()} TRAINING COMPLETED SUCCESSFULLY!")
            print("=" * 60)
            print(f"📊 Test Accuracy: {test_acc:.4f}")
            print(f"📉 Test Loss: {test_loss:.4f}")
            print(f"📁 Models saved in: {self.config.MODELS_DIR}")
            print(f"📈 Results saved in: {self.config.RESULTS_DIR}")
            
            return model, results
            
        except Exception as e:
            print(f"❌ Error during training: {str(e)}")
            import traceback
            traceback.print_exc()
            return None, None

def main():
    """Main function"""
    # You can choose between 'custom' and 'mobilenet'
    model_type = 'custom'  # Change to 'mobilenet' for MobileNetV2
    
    trainer = CNNTrainer(model_type=model_type)
    model, results = trainer.run_training()
    
    if model is not None:
        print(f"\n✨ {model_type.upper()} CNN training completed successfully!")
    else:
        print(f"\n💥 {model_type.upper()} CNN training failed!")

if __name__ == "__main__":
    main()
