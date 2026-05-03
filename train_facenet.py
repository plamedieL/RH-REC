import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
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

class FaceNetTrainer:
    def __init__(self, dataset_path, img_size=(224, 224), batch_size=32):
        self.dataset_path = Path(dataset_path)
        self.img_size = img_size
        self.batch_size = batch_size
        self.num_classes = 0
        self.class_names = []
        self.class_to_idx = {}
        
    def load_and_preprocess_data(self):
        """Load and preprocess the dataset"""
        print("Loading and preprocessing data for FaceNet...")
        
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
    
    def create_data_generators(self, X_train, X_val, X_test, y_train, y_val, y_test):
        """Create data generators with augmentation"""
        train_datagen = ImageDataGenerator(
            rotation_range=15,
            width_shift_range=0.1,
            height_shift_range=0.1,
            horizontal_flip=True,
            brightness_range=[0.8, 1.2],
            zoom_range=0.1,
            fill_mode='nearest'
        )
        
        val_datagen = ImageDataGenerator()
        test_datagen = ImageDataGenerator()
        
        train_generator = train_datagen.flow(
            X_train, y_train, 
            batch_size=self.batch_size, 
            shuffle=True
        )
        
        val_generator = val_datagen.flow(
            X_val, y_val, 
            batch_size=self.batch_size, 
            shuffle=False
        )
        
        test_generator = test_datagen.flow(
            X_test, y_test, 
            batch_size=self.batch_size, 
            shuffle=False
        )
        
        return train_generator, val_generator, test_generator
    
    def build_facenet_model(self):
        """Build FaceNet-like model architecture"""
        print("Building FaceNet-like model...")
        
        # FaceNet-inspired architecture (simplified version)
        model = models.Sequential([
            # Initial convolution block
            layers.Conv2D(64, (7, 7), strides=2, padding='same', activation='relu', 
                         input_shape=(*self.img_size, 3)),
            layers.BatchNormalization(),
            layers.MaxPooling2D((3, 3), strides=2, padding='same'),
            
            # Inception-like blocks (simplified)
            layers.Conv2D(64, (1, 1), activation='relu'),
            layers.Conv2D(192, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((3, 3), strides=2, padding='same'),
            
            # Deep convolution blocks
            layers.Conv2D(192, (1, 1), activation='relu'),
            layers.Conv2D(384, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            
            layers.Conv2D(384, (1, 1), activation='relu'),
            layers.Conv2D(256, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            
            layers.Conv2D(256, (1, 1), activation='relu'),
            layers.Conv2D(256, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            
            # Global pooling and embedding
            layers.GlobalAveragePooling2D(),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            # Final embedding layer (128-dimensional embedding)
            layers.Dense(128, activation='relu', name='embedding'),
            layers.BatchNormalization(),
            
            # Classification head
            layers.Dropout(0.3),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        return model
    
    def train_model(self, epochs=50):
        """Train FaceNet model"""
        print("Starting FaceNet training...")
        print("=" * 50)
        
        # Create models directory
        os.makedirs('models', exist_ok=True)
        
        # Load and preprocess data
        X_train, X_val, X_test, y_train, y_val, y_test = self.load_and_preprocess_data()
        
        # Create data generators
        train_gen, val_gen, test_gen = self.create_data_generators(
            X_train, X_val, X_test, y_train, y_val, y_test
        )
        
        # Build model
        model = self.build_facenet_model()
        model.summary()
        
        # Compile model
        model.compile(
            optimizer=optimizers.Adam(learning_rate=0.0001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Callbacks
        checkpoint_cb = callbacks.ModelCheckpoint(
            'models/facenet_best.h5',
            save_best_only=True,
            monitor='val_accuracy',
            mode='max'
        )
        
        early_stopping_cb = callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=10,
            restore_best_weights=True
        )
        
        reduce_lr_cb = callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7
        )
        
        # Train model
        print("Training FaceNet...")
        history = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=epochs,
            callbacks=[checkpoint_cb, early_stopping_cb, reduce_lr_cb],
            verbose=1
        )
        
        # Save model
        model.save('models/facenet_final.h5')
        
        # Save history
        with open('models/facenet_history.pkl', 'wb') as f:
            pickle.dump(history.history, f)
        
        # Evaluate model
        print("Evaluating FaceNet...")
        y_pred = model.predict(test_gen)
        y_pred_classes = np.argmax(y_pred, axis=1)
        
        test_loss, test_acc = model.evaluate(test_gen, verbose=0)
        print(f"Test Accuracy: {test_acc:.4f}")
        print(f"Test Loss: {test_loss:.4f}")
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred_classes, target_names=self.class_names[:10]))
        
        # Plot training history
        self.plot_training_history(history.history)
        
        # Plot confusion matrix
        self.plot_confusion_matrix(y_test, y_pred_classes)
        
        # Save results
        results = {
            'test_accuracy': test_acc,
            'test_loss': test_loss,
            'final_val_accuracy': history.history['val_accuracy'][-1],
            'final_val_loss': history.history['val_loss'][-1]
        }
        
        with open('models/facenet_results.pkl', 'wb') as f:
            pickle.dump(results, f)
        
        print(f"\nFaceNet Training Complete!")
        print(f"Test Accuracy: {test_acc:.4f}")
        print("Model and results saved in 'models' directory.")
        
        return model, results
    
    def plot_training_history(self, history):
        """Plot training history"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Accuracy
        ax1.plot(history['accuracy'], label='Training Accuracy')
        ax1.plot(history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('FaceNet - Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True)
        
        # Loss
        ax2.plot(history['loss'], label='Training Loss')
        ax2.plot(history['val_loss'], label='Validation Loss')
        ax2.set_title('FaceNet - Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig('models/facenet_history.png')
        plt.close()
    
    def plot_confusion_matrix(self, y_true, y_pred_classes):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred_classes)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm[:20, :20], annot=True, fmt='d', cmap='Blues', 
                   xticklabels=self.class_names[:20], yticklabels=self.class_names[:20])
        plt.title('FaceNet - Confusion Matrix (First 20 classes)')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        plt.savefig('models/facenet_confusion_matrix.png')
        plt.close()

def main():
    # Configuration
    dataset_path = "archive/lfw-deepfunneled/lfw-deepfunneled"
    img_size = (224, 224)
    batch_size = 32
    epochs = 50
    
    # Check if dataset exists
    if not os.path.exists(dataset_path):
        print(f"Dataset path not found: {dataset_path}")
        return
    
    # Create trainer
    trainer = FaceNetTrainer(dataset_path, img_size, batch_size)
    
    # Train FaceNet model
    try:
        model, results = trainer.train_model(epochs)
        print("\n🎉 FaceNet training completed successfully!")
        
    except Exception as e:
        print(f"Error during training: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
