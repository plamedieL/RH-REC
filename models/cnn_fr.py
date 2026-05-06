# Script d'entraînement CNN personnalisé pour reconnaissance faciale
# Utilise le transfert learning avec le dataset LFW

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

class Configuration:
    # Paramètres d'entraînement
    def __init__(self):
        self.chemin_dataset = "data/lfw-deepfunneled/lfw-deepfunneled"
        self.taille_image = (224, 224)
        self.taille_batch = 32
        self.epochs = 50
        self.taux_apprentissage = 0.0001
        self.taille_test = 0.2
        self.taille_validation = 0.2
        self.graine_aleatoire = 42
        self.patience = 10
        self.dossier_modeles = "models"
        self.dossier_resultats = "models"

class ChargeurDonnees:
    # Gère le chargement et le prétraitement des données
    def __init__(self, config):
        self.config = config
        self.chemin_dataset = Path(config.chemin_dataset)
        self.noms_classes = []
        self.classe_vers_index = {}
        
    def charger_donnees(self):
        # Charger et prétraiter le dataset
        print("=" * 60)
        print("CHARGEMENT DES DONNÉES")
        print("=" * 60)
        
        # Obtenir tous les dossiers de personnes
        dossiers_personnes = [f for f in self.chemin_dataset.iterdir() if f.is_dir()]
        self.noms_classes = sorted([f.name for f in dossiers_personnes])
        self.classe_vers_index = {nom: idx for idx, nom in enumerate(self.noms_classes)}
        nb_classes = len(self.noms_classes)
        
        print(f"✓ {nb_classes} classes trouvées")
        print(f"✓ Dataset: {self.chemin_dataset}")
        
        # Charger images et labels
        images = []
        labels = []
        
        for nom_classe in tqdm(self.noms_classes, desc="Chargement"):
            dossier_classe = self.chemin_dataset / nom_classe
            fichiers_images = [f for f in dossier_classe.iterdir() 
                             if f.suffix.lower() in ['.jpg', '.jpeg', '.png']]
            
            for chemin_img in fichiers_images:
                try:
                    img = cv2.imread(str(chemin_img))
                    if img is not None:
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        img = cv2.resize(img, self.config.taille_image)
                        img = img.astype(np.float32) / 255.0
                        images.append(img)
                        labels.append(self.classe_vers_index[nom_classe])
                except Exception as e:
                    print(f"Erreur {chemin_img}: {e}")
        
        X = np.array(images)
        y = np.array(labels)
        
        print(f"✓ {len(X)} images chargées")
        print(f"✓ Forme: {X.shape}")
        
        # Séparer données
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.config.taille_test, 
            random_state=self.config.graine_aleatoire, stratify=y
        )
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=self.config.taille_validation, 
            random_state=self.config.graine_aleatoire, stratify=y_train
        )
        
        print(f"✓ Entraînement: {len(X_train)} images")
        print(f"✓ Validation: {len(X_val)} images")
        print(f"✓ Test: {len(X_test)} images")
        
        return X_train, X_val, X_test, y_train, y_val, y_test, nb_classes

class GenerateurDonnees:
    # Gère la génération de données avec augmentation
    def __init__(self, config):
        self.config = config
        
    def creer_generateurs(self, X_train, X_val, X_test, y_train, y_val, y_test):
        print("\nCRÉATION DES GÉNÉRATEURS")
        
        # Générateur d'entraînement avec augmentation plus forte pour CNN
        gen_train = ImageDataGenerator(
            rotation_range=20,
            width_shift_range=0.15,
            height_shift_range=0.15,
            horizontal_flip=True,
            brightness_range=[0.7, 1.3],
            zoom_range=0.15,
            shear_range=0.1,
            fill_mode='nearest'
        )
        
        # Générateurs de validation et test (sans augmentation)
        gen_val = ImageDataGenerator()
        gen_test = ImageDataGenerator()
        
        train_gen = gen_train.flow(
            X_train, y_train, 
            batch_size=self.config.taille_batch, 
            shuffle=True
        )
        
        val_gen = gen_val.flow(
            X_val, y_val, 
            batch_size=self.config.taille_batch, 
            shuffle=False
        )
        
        test_gen = gen_test.flow(
            X_test, y_test, 
            batch_size=self.config.taille_batch, 
            shuffle=False
        )
        
        print("✓ Générateurs créés")
        return train_gen, val_gen, test_gen

class ConstructeurModele:
    # Construit le modèle CNN
    def __init__(self, config):
        self.config = config
        
    def construire_cnn_personnalise(self, nb_classes):
        print("\nCONSTRUCTION DU MODÈLE CNN PERSONNALISÉ")
        
        modele = models.Sequential([
            # Premier bloc convolutionnel
            layers.Conv2D(64, (3, 3), activation='relu', padding='same', 
                         input_shape=(*self.config.taille_image, 3), name='conv1_1'),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same', name='conv1_2'),
            layers.BatchNormalization(name='bn1'),
            layers.MaxPooling2D((2, 2), name='pool1'),
            layers.Dropout(0.25, name='dropout1'),
            
            # Deuxième bloc convolutionnel
            layers.Conv2D(128, (3, 3), activation='relu', padding='same', name='conv2_1'),
            layers.Conv2D(128, (3, 3), activation='relu', padding='same', name='conv2_2'),
            layers.BatchNormalization(name='bn2'),
            layers.MaxPooling2D((2, 2), name='pool2'),
            layers.Dropout(0.25, name='dropout2'),
            
            # Troisième bloc convolutionnel
            layers.Conv2D(256, (3, 3), activation='relu', padding='same', name='conv3_1'),
            layers.Conv2D(256, (3, 3), activation='relu', padding='same', name='conv3_2'),
            layers.Conv2D(256, (3, 3), activation='relu', padding='same', name='conv3_3'),
            layers.BatchNormalization(name='bn3'),
            layers.MaxPooling2D((2, 2), name='pool3'),
            layers.Dropout(0.3, name='dropout3'),
            
            # Quatrième bloc convolutionnel
            layers.Conv2D(512, (3, 3), activation='relu', padding='same', name='conv4_1'),
            layers.Conv2D(512, (3, 3), activation='relu', padding='same', name='conv4_2'),
            layers.BatchNormalization(name='bn4'),
            layers.MaxPooling2D((2, 2), name='pool4'),
            layers.Dropout(0.3, name='dropout4'),
            
            # Global average pooling
            layers.GlobalAveragePooling2D(name='gap'),
            
            # Couches denses
            layers.Dense(1024, activation='relu', name='fc1'),
            layers.BatchNormalization(name='bn_fc1'),
            layers.Dropout(0.5, name='dropout_fc1'),
            
            layers.Dense(512, activation='relu', name='fc2'),
            layers.BatchNormalization(name='bn_fc2'),
            layers.Dropout(0.3, name='dropout_fc2'),
            
            # Couche de sortie
            layers.Dense(nb_classes, activation='softmax', name='predictions')
        ])
        
        print(f"✓ Architecture CNN créée pour {nb_classes} classes")
        print("✓ 4 blocs convolutifs + couches denses")
        print("✓ Batch Normalization et Dropout inclus")
        
        return modele
    
    def construire_mobilenetv2(self, nb_classes):
        print("\nCONSTRUCTION DU MODÈLE MOBILENETV2")
        
        # Charger MobileNetV2 pré-entraîné
        base_model = MobileNetV2(
            weights='imagenet',
            include_top=False,
            input_shape=(*self.config.taille_image, 3),
            alpha=1.0
        )
        
        print("✓ MobileNetV2 pré-entraîné chargé")
        
        # Geler les couches pour transfert learning
        for layer in base_model.layers[:-20]:
            layer.trainable = False
        
        print("✓ Couches gelées (transfert learning)")
        
        # Ajouter tête de classification
        modele = models.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(name='gap'),
            layers.Dense(512, activation='relu', name='fc1'),
            layers.Dropout(0.5, name='dropout1'),
            layers.Dense(256, activation='relu', name='fc2'),
            layers.Dropout(0.3, name='dropout2'),
            layers.Dense(nb_classes, activation='softmax', name='predictions')
        ])
        
        print(f"✓ Tête de classification ajoutée pour {nb_classes} classes")
        return modele

class GestionnaireCallbacks:
    # Gère les callbacks d'entraînement
    def __init__(self, config):
        self.config = config
        
    def creer_callbacks(self, nom_modele):
        # Créer dossiers
        os.makedirs(self.config.dossier_modeles, exist_ok=True)
        os.makedirs(self.config.dossier_resultats, exist_ok=True)
        
        # Callback de sauvegarde
        checkpoint_cb = callbacks.ModelCheckpoint(
            f'{self.config.dossier_modeles}/{nom_modele}_meilleur.h5',
            save_best_only=True,
            monitor='val_accuracy',
            mode='max',
            verbose=1
        )
        
        # Early stopping
        early_stopping_cb = callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=self.config.patience,
            restore_best_weights=True,
            verbose=1
        )
        
        # Réduction du taux d'apprentissage
        reduce_lr_cb = callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
        
        # Logger CSV
        csv_logger_cb = callbacks.CSVLogger(
            f'{self.config.dossier_resultats}/{nom_modele}_log.csv',
            append=True
        )
        
        return [checkpoint_cb, early_stopping_cb, reduce_lr_cb, csv_logger_cb]

class EntraîneurModele:
    # Gère l'entraînement du modèle
    def __init__(self, config):
        self.config = config
        
    def compiler_modele(self, modele):
        modele.compile(
            optimizer=optimizers.Adam(learning_rate=self.config.taux_apprentissage),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        return modele
        
    def entraîner_modele(self, modele, train_gen, val_gen, callbacks_list):
        print("\nENTRAÎNEMENT DU MODÈLE")
        
        historique = modele.fit(
            train_gen,
            validation_data=val_gen,
            epochs=self.config.epochs,
            callbacks=callbacks_list,
            verbose=1
        )
        
        return historique

class EvaluateurModele:
    # Évalue le modèle
    def __init__(self, config, noms_classes):
        self.config = config
        self.noms_classes = noms_classes
        
    def evaluer_modele(self, modele, test_gen, y_test):
        print("\nÉVALUATION DU MODÈLE")
        
        # Prédictions
        y_pred = modele.predict(test_gen)
        y_pred_classes = np.argmax(y_pred, axis=1)
        
        # Métriques
        test_loss, test_acc = modele.evaluate(test_gen, verbose=0)
        
        print(f"✓ Accuracy test: {test_acc:.4f}")
        print(f"✓ Loss test: {test_loss:.4f}")
        
        # Rapport de classification
        print("\nRAPPORT DE CLASSIFICATION (10 premières classes):")
        print(classification_report(
            y_test, y_pred_classes, 
            target_names=self.noms_classes[:10],
            digits=4
        ))
        
        return test_acc, test_loss, y_pred_classes

class Visualiseur:
    # Gère les visualisations
    def __init__(self, config):
        self.config = config
        
    def tracer_historique(self, historique, nom_modele):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Accuracy
        ax1.plot(historique['accuracy'], label='Entraînement', linewidth=2)
        ax1.plot(historique['val_accuracy'], label='Validation', linewidth=2)
        ax1.set_title(f'{nom_modele} - Accuracy')
        ax1.set_xlabel('Époque')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Loss
        ax2.plot(historique['loss'], label='Entraînement', linewidth=2)
        ax2.plot(historique['val_loss'], label='Validation', linewidth=2)
        ax2.set_title(f'{nom_modele} - Loss')
        ax2.set_xlabel('Époque')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{self.config.dossier_resultats}/{nom_modele}_historique.png', 
                    dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✓ Graphique d'historique sauvegardé")
        
    def tracer_matrice_confusion(self, y_true, y_pred_classes, nom_modele):
        cm = confusion_matrix(y_true, y_pred_classes)
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm[:20, :20], annot=True, fmt='d', cmap='Blues', 
                   xticklabels=self.noms_classes[:20], 
                   yticklabels=self.noms_classes[:20])
        plt.title(f'{nom_modele} - Matrice de Confusion (20 premières classes)')
        plt.xlabel('Prédit')
        plt.ylabel('Réel')
        plt.tight_layout()
        plt.savefig(f'{self.config.dossier_resultats}/{nom_modele}_matrice_confusion.png', 
                    dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✓ Matrice de confusion sauvegardée")

class EntraîneurCNN:
    # Classe principale pour l'entraînement CNN
    def __init__(self, type_modele='personnalise'):
        self.config = Configuration()
        self.chargeur = ChargeurDonnees(self.config)
        self.gen_donnees = GenerateurDonnees(self.config)
        self.constructeur = ConstructeurModele(self.config)
        self.gestionnaire_callbacks = GestionnaireCallbacks(self.config)
        self.entraîneur = EntraîneurModele(self.config)
        self.visualiseur = Visualiseur(self.config)
        self.type_modele = type_modele
        
    def lancer_entrainement(self):
        print(f"🚀 DÉMARRAGE ENTRAÎNEMENT CNN {self.type_modele.upper()}")
        print("=" * 60)
        
        try:
            # Charger données
            X_train, X_val, X_test, y_train, y_val, y_test, nb_classes = self.chargeur.charger_donnees()
            
            # Créer générateurs
            train_gen, val_gen, test_gen = self.gen_donnees.creer_generateurs(
                X_train, X_val, X_test, y_train, y_val, y_test
            )
            
            # Construire modèle
            if self.type_modele == 'personnalise':
                modele = self.constructeur.construire_cnn_personnalise(nb_classes)
                nom_modele = 'cnn_personnalise'
            elif self.type_modele == 'mobilenet':
                modele = self.constructeur.construire_mobilenetv2(nb_classes)
                nom_modele = 'mobilenetv2'
            else:
                raise ValueError("type_modele doit être 'personnalise' ou 'mobilenet'")
            
            modele.summary()
            
            # Compiler
            modele = self.entraîneur.compiler_modele(modele)
            
            # Créer callbacks
            callbacks_list = self.gestionnaire_callbacks.creer_callbacks(nom_modele)
            
            # Entraîner
            historique = self.entraîneur.entraîner_modele(modele, train_gen, val_gen, callbacks_list)
            
            # Sauvegarder modèle
            modele.save(f'{self.config.dossier_modeles}/{nom_modele}_final.h5')
            print("✓ Modèle final sauvegardé")
            
            # Sauvegarder historique
            with open(f'{self.config.dossier_resultats}/{nom_modele}_historique.pkl', 'wb') as f:
                pickle.dump(historique.history, f)
            print("✓ Historique sauvegardé")
            
            # Évaluer
            evaluateur = EvaluateurModele(self.config, self.chargeur.noms_classes)
            test_acc, test_loss, y_pred_classes = evaluateur.evaluer_modele(modele, test_gen, y_test)
            
            # Visualiser
            self.visualiseur.tracer_historique(historique.history, nom_modele)
            self.visualiseur.noms_classes = self.chargeur.noms_classes
            self.visualiseur.tracer_matrice_confusion(y_test, y_pred_classes, nom_modele)
            
            # Sauvegarder résultats
            resultats = {
                'accuracy_test': float(test_acc),
                'loss_test': float(test_loss),
                'accuracy_val_finale': float(historique.history['val_accuracy'][-1]),
                'loss_val_finale': float(historique.history['val_loss'][-1]),
                'nb_classes': nb_classes,
                'type_modele': self.type_modele
            }
            
            with open(f'{self.config.dossier_resultats}/{nom_modele}_resultats.pkl', 'wb') as f:
                pickle.dump(resultats, f)
            
            print("\n" + "=" * 60)
            print(f"🎉 ENTRAÎNEMENT {nom_modele.upper()} TERMINÉ!")
            print("=" * 60)
            print(f"📊 Accuracy test: {test_acc:.4f}")
            print(f"📉 Loss test: {test_loss:.4f}")
            
            return modele, resultats
            
        except Exception as e:
            print(f"❌ Erreur: {str(e)}")
            return None, None

def main():
    # Choisir le type de modèle: 'personnalise' ou 'mobilenet'
    type_modele = 'personnalise'  # Modifier pour 'mobilenet' si voulu
    
    entraîneur = EntraîneurCNN(type_modele=type_modele)
    modele, resultats = entraîneur.lancer_entrainement()
    
    if modele is not None:
        print(f"\n✨ Entraînement CNN {type_modele} réussi!")
    else:
        print(f"\n💥 Entraînement CNN {type_modele} échoué!")

if __name__ == "__main__":
    main()
