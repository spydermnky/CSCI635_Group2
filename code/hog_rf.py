from pathlib import Path
import numpy as np
from PIL import Image
from skimage.feature import hog
from skimage.transform import resize
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split, GridSearchCV, LearningCurveDisplay
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import matplotlib.pyplot as plt

forest = False
save = False

if save:
    data_dir = Path('../data/PetImages')
    class_names = sorted(p.name for p in data_dir.iterdir() if p.is_dir())
    label_to_index = {name: idx for idx, name in enumerate(class_names)}
    
    target_size = (224, 224)
    features = []
    labels = []
    
    for class_name in class_names:
        print(class_name)
        for img_path in (data_dir / class_name).iterdir():
            with Image.open(img_path) as pillow_image:
                gray_arr = np.asarray(pillow_image.convert('L'))
            
            resized = resize(gray_arr, target_size, anti_aliasing=True)
            vec = hog(
                resized,
                orientations = 9,
                pixels_per_cell = (32, 32),
                cells_per_block = (2, 2),
                block_norm = 'L2-Hys',
                feature_vector = True,
                )
            features.append(vec)
            labels.append(label_to_index[class_name])
    
    X = np.vstack(features)
    y = np.asarray(labels)
    
    np.savez_compressed("hog_cache.npz", X=X, y=y)

else:
    data = np.load('hog_cache.npz')
    X = data['X']
    y = data['y']

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size = 0.3, stratify = y, random_state = 42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size = 0.5, stratify = y_temp, random_state = 42)

if forest:
    clf = RandomForestClassifier(
        n_estimators = 400,
        max_depth = 15,
        n_jobs = -1,
        random_state = 42,
        verbose = 1
    )
    
    clf.fit(X_train, y_train)
    preds = clf.predict(X_val)
    print(f'Validation accuracy forest: {accuracy_score(y_val, preds):.3f}')

model = make_pipeline(
    StandardScaler(),
    SVC(kernel="rbf", C=2.0, gamma="scale", random_state=42, verbose = 1),
)
model.fit(X_train, y_train)
svm_preds = model.predict(X_val)
print(f'Validation accuracy svm: {accuracy_score(y_val, svm_preds):.3f}')
svm_preds_test = model.predict(X_test)
print(f'Test accuracy svm: {accuracy_score(y_test, svm_preds_test):.3f}')