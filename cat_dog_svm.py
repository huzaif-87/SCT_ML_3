import os
import cv2
import numpy as np
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import time
import joblib

IMG_SIZE = 128
TRAIN_DIR = 'train/train'  # Correct relative path if run from ex3

def extract_features_and_labels():
    print("Loading MobileNetV2 (Include top=False)...")
    model = MobileNetV2(weights='imagenet', include_top=False, pooling='avg', input_shape=(IMG_SIZE, IMG_SIZE, 3))
    
    files = os.listdir(TRAIN_DIR)
    num_samples = len(files)
    
    X = np.empty((num_samples, 1280), dtype=np.float32)
    y = np.empty((num_samples,), dtype=np.int8)
    
    batch_size = 200
    images_batch = []
    labels_batch = []
    count = 0
    
    print(f"Extracting features for {num_samples} images...")
    start_time = time.time()
    
    for i, file in enumerate(files):
        label = 0 if 'cat' in file else 1
        img_path = os.path.join(TRAIN_DIR, file)
        
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            images_batch.append(img)
            labels_batch.append(label)
        
        if len(images_batch) == batch_size or i == num_samples - 1:
            if len(images_batch) > 0:
                batch_np = np.array(images_batch, dtype=np.float32)
                batch_np = preprocess_input(batch_np)
                preds = model.predict(batch_np, verbose=0)
                
                X[count:count+len(preds)] = preds
                y[count:count+len(preds)] = labels_batch
                count += len(preds)
                
                images_batch = []
                labels_batch = []
            
            if (i+1) % 2000 == 0:
                print(f"Processed {i+1}/{num_samples} images in {time.time() - start_time:.2f} seconds.")
                
    # Truncate in case some images failed to load
    X = X[:count]
    y = y[:count]
    
    return X, y

if __name__ == "__main__":
    if not os.path.exists(TRAIN_DIR):
        print(f"Error: Could not find {TRAIN_DIR}")
        exit(1)
        
    X, y = extract_features_and_labels()
    
    print("Splitting data into train and validation sets (80/20)...")
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    print("Training LinearSVC...")
    start_time = time.time()
    svm = LinearSVC(C=0.05, max_iter=2000, random_state=42) # Smaller C handles noisy high-dim spaces well
    svm.fit(X_train_scaled, y_train)
    print(f"SVM trained in {time.time() - start_time:.2f} seconds.")
    
    print("Evaluating model...")
    y_pred = svm.predict(X_val_scaled)
    acc = accuracy_score(y_val, y_pred)
    
    print("\n" + "="*40)
    print("--- Validation Results ---")
    print(f"Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_val, y_pred, target_names=['Cat (0)', 'Dog (1)']))
    print("="*40 + "\n")
    
    model_filename = "cat_dog_svm_model.pkl"
    joblib.dump({'model': svm, 'scaler': scaler}, model_filename)
    print(f"Model saved to {model_filename}")
