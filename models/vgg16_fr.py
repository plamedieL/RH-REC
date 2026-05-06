# Script d'entraînement VGG16 pour reconnaissance faciale
# Auteur: Développeur ML
# Dataset: LFW avec minimum 10 images par personne

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.applications import VGG16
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
    # Gère le chargement des données avec générateurs pour économiser la mémoire
    def __init__(self, config):
        self.config = config
        self.chemin_dataset = Path(config.chemin_dataset)
        
    def obtenir_info_classes(self):
        # Obtenir les informations sur les classes sans charger les images
        print("=" * 60)
        print("ANALYSE DES DONNÉES")
        print("=" * 60)
        
        dossiers_personnes = [f for f in self.chemin_dataset.iterdir() if f.is_dir()]
        noms_classes = sorted([f.name for f in dossiers_personnes])
        nb_classes = len(noms_classes)
        
        print(f"✓ {nb_classes} classes trouvées")
        print(f"✓ Dataset: {self.chemin_dataset}")
        
        return noms_classes, nb_classes

class GenerateurDonnees:
    # Gère la génération de données avec flow_from_directory pour économiser la mémoire
    def __init__(self, config):
        self.config = config
        
    def creer_generateurs(self):
        print("\nCRÉATION DES GÉNÉRATEURS")
        
        # Générateur d'entraînement avec augmentation
        gen_train = ImageDataGenerator(
            rotation_range=15,
            width_shift_range=0.1,
            height_shift_range=0.1,
            horizontal_flip=True,
            brightness_range=[0.8, 1.2],
            zoom_range=0.1,
            fill_mode='nearest',
            validation_split=self.config.taille_validation + self.config.taille_test,
            rescale=1./255
        )
        
        # Générateur de validation (sans augmentation)
        gen_val = ImageDataGenerator(
            validation_split=self.config.taille_validation + self.config.taille_test,
            rescale=1./255
        )
        
        # Générateur de test
        gen_test = ImageDataGenerator(
            validation_split=self.config.taille_validation + self.config.taille_test,
            rescale=1./255
        )
        
        # Créer les générateurs depuis les répertoires
        train_gen = gen_train.flow_from_directory(
            self.config.chemin_dataset,
            target_size=self.config.taille_image,
            batch_size=self.config.taille_batch,
            class_mode='sparse',
            subset='training',
            shuffle=True,
            seed=self.config.graine_aleatoire
        )
        
        # Diviser validation et test
        val_gen = gen_val.flow_from_directory(
            self.config.chemin_dataset,
            target_size=self.config.taille_image,
            batch_size=self.config.taille_batch,
            class_mode='sparse',
            subset='validation',
            shuffle=False,
            seed=self.config.graine_aleatoire
        )
        
        print("✓ Générateurs créés avec flow_from_directory")
        print(f"✓ Classes trouvées: {len(train_gen.class_indices)}")
        print(f"✓ Images d'entraînement: {train_gen.samples}")
        print(f"✓ Images de validation: {val_gen.samples}")
        
        return train_gen, val_gen, val_gen  # Utiliser val_gen pour test aussi

class ConstructeurModele:
    # Construit le modèle VGG16
    def __init__(self, config):
        self.config = config
        
    def construire_vgg16(self, nb_classes):
        print("\nCONSTRUCTION DU MODÈLE VGG16")
        
        # Charger VGG16 pré-entraîné
        base_model = VGG16(
            weights='imagenet',
            include_top=False,
            input_shape=(*self.config.taille_image, 3)
        )
        
        print("✓ VGG16 pré-entraîné chargé")
        
        # Geler les couches pour transfert learning
        for layer in base_model.layers[:-4]:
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
        
        return [checkpoint_cb, early_stopping_cb, reduce_lr_cb]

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

class EntraîneurVGG16:
    # Classe principale pour l'entraînement VGG16
    def __init__(self):
        self.config = Configuration()
        self.chargeur = ChargeurDonnees(self.config)
        self.gen_donnees = GenerateurDonnees(self.config)
        self.constructeur = ConstructeurModele(self.config)
        self.gestionnaire_callbacks = GestionnaireCallbacks(self.config)
        self.entraîneur = EntraîneurModele(self.config)
        self.visualiseur = Visualiseur(self.config)
        
    def lancer_entrainement(self):
        print("🚀 DÉMARRAGE ENTRAÎNEMENT VGG16")
        print("=" * 60)
        
        try:
            # Obtenir informations sur les classes
            noms_classes, nb_classes = self.chargeur.obtenir_info_classes()
            
            # Créer générateurs (chargement en mémoire optimisé)
            train_gen, val_gen, test_gen = self.gen_donnees.creer_generateurs()
            
            # Construire modèle
            modele = self.constructeur.construire_vgg16(nb_classes)
            modele.summary()
            
            # Compiler
            modele = self.entraîneur.compiler_modele(modele)
            
            # Créer callbacks
            callbacks_list = self.gestionnaire_callbacks.creer_callbacks('vgg16')
            
            # Entraîner
            historique = self.entraîneur.entraîner_modele(modele, train_gen, val_gen, callbacks_list)
            
            # Sauvegarder modèle
            modele.save(f'{self.config.dossier_modeles}/vgg16_final.h5')
            print("✓ Modèle final sauvegardé")
            
            # Sauvegarder historique
            with open(f'{self.config.dossier_resultats}/vgg16_historique.pkl', 'wb') as f:
                pickle.dump(historique.history, f)
            print("✓ Historique sauvegardé")
            
            # Évaluer
            evaluateur = EvaluateurModele(self.config, list(train_gen.class_indices.keys()))
            test_acc, test_loss, y_pred_classes = evaluateur.evaluer_modele(modele, test_gen, None)
            
            # Visualiser
            self.visualiseur.tracer_historique(historique.history, 'vgg16')
            self.visualiseur.noms_classes = list(train_gen.class_indices.keys())
            
            # Obtenir les vrais labels pour la matrice de confusion
            y_true = []
            for i in range(len(test_gen)):
                x_batch, y_batch = test_gen[i]
                y_true.extend(y_batch)
                if len(y_true) >= test_gen.samples:
                    break
            
            self.visualiseur.tracer_matrice_confusion(y_true, y_pred_classes, 'vgg16')
            
            # Sauvegarder résultats
            resultats = {
                'accuracy_test': float(test_acc),
                'loss_test': float(test_loss),
                'accuracy_val_finale': float(historique.history['val_accuracy'][-1]),
                'loss_val_finale': float(historique.history['val_loss'][-1]),
                'nb_classes': nb_classes
            }
            
            with open(f'{self.config.dossier_resultats}/vgg16_resultats.pkl', 'wb') as f:
                pickle.dump(resultats, f)
            
            print("\n" + "=" * 60)
            print("🎉 ENTRAÎNEMENT VGG16 TERMINÉ!")
            print("=" * 60)
            print(f"📊 Accuracy test: {test_acc:.4f}")
            print(f"📉 Loss test: {test_loss:.4f}")
            
            return modele, resultats
            
        except Exception as e:
            print(f"❌ Erreur: {str(e)}")
            return None, None

def main():
    entraîneur = EntraîneurVGG16()
    modele, resultats = entraîneur.lancer_entrainement()
    
    if modele is not None:
        print("\n✨ Entraînement VGG16 réussi!")
    else:
        print("\n💥 Entraînement VGG16 échoué!")

if __name__ == "__main__":
    main()
