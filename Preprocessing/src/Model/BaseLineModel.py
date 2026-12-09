from abc import ABC, abstractmethod
import pathlib
import tensorflow as tf
import numpy as np
import numpy as np
import joblib
from sklearn.utils.class_weight import compute_class_weight
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    log_loss,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
 
 
class BaseLineModel(ABC):
    def __init__(self, Feature_type):
        self.Feature_type = Feature_type
        self.Model = None
    
    @abstractmethod
    def fit_model(self, X_train: np.ndarray , Y_train: np.ndarray, X_valid: np.ndarray = None, Y_valid: np.ndarray = None):
        pass
    
    @abstractmethod
    def predict_proba(self, X_train: np.ndarray) -> np.ndarray:
        pass
    
    @abstractmethod
    def save(self, path: pathlib.Path):
        pass
    
    @abstractmethod
    def predict(self, X_train: np.ndarray) -> np.ndarray:
        pass

        

class LogisticModel(BaseLineModel):
    def __init__(self, C: float = 0.5, max_iter: int = 1000):
        super().__init__(Feature_type="1D")
        self.Model = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=C, class_weight= "balanced" ,max_iter= max_iter, random_state=42  ))])
        
    def fit_model(self, X_train, Y_train, X_valid, Y_valid):
        self.Model.fit(X_train, Y_train)
    
    def predict_proba(self, X_train):
        return self.Model.predict_proba(X_train)
    
    def predict(self, X_train: np.ndarray):
        return self.Model.predict(X_train)
    
    def save(self, path: pathlib.Path):
        path_dir = pathlib.Path(path)
        path_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.Model, str(path_dir/f"_LogisticModel.joblib"))
    
    
class CNN3Model(BaseLineModel):
    def __init__(self, input_type = (40,201,1), lr = 1e-3, epochs=30, batch_size=32):
        super().__init__(Feature_type="2D")
        self.input_shape = input_type
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.Model = self._build_model()
        self.Model.compile(optimizer = tf.keras.optimizers.Adam(learning_rate=self.lr), loss=tf.keras.losses.BinaryCrossentropy(), metrics=["accuracy"])
        self.Model.summary()
    
    
    def _build_model(self):
        #Danh sách bộ lộc phân tầng cho từng tầng lớp của CNN lớp 1:16 chỉ ra những nét đơn giản -> 3:64 chỉ ra các đặc trưng phức tạp
        filters = [16,32,64]
        #Định nghĩa đầu vào layers để keras kiểm lỗi shape tự động trước khi chạy
        inputs = tf.keras.layers.Input(shape=self.input_shape)
        x = inputs
        for f in filters :
            x = tf.keras.layers.Conv2D(filters=f, kernel_size=(3,3),   padding="same", use_bias=False)(x)
            x = tf.keras.layers.BatchNormalization()(x)
            x = tf.keras.layers.ReLU()(x)
            x = tf.keras.layers.MaxPool2D(pool_size=(2,2))(x)
        x = tf.keras.layers.AveragePooling2D(pool_size=(1, 25))(x)
        x = tf.keras.layers.Flatten()(x)
        x = tf.keras.layers.Dropout(rate=0.4)(x)
        x = tf.keras.layers.Dense(32, activation="relu")(x)
        x = tf.keras.layers.Dropout(rate=0.3)(x)
        outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
        return tf.keras.Model(inputs=inputs, outputs=outputs)

    def fit_model(self, X_train, Y_train, X_valid = None, Y_valid = None):
        if X_valid is None or Y_valid is None:
            raise ValueError
        classes = np.unique(Y_train)
        weights = compute_class_weight(class_weight="balanced", classes=classes, y=Y_train)
        Early_stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
        Reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6)
        Callbacks = [Early_stop, Reduce_lr]
        self.Model.fit(X_train,Y_train,validation_data=(X_valid,Y_valid), epochs=self.epochs, batch_size=self.batch_size, callbacks=Callbacks, class_weight=dict(zip(classes, weights)))
        
    def predict_proba(self, X_train):
        proba_cry = self.Model.predict(X_train, batch_size=self.batch_size, verbose=0)
        proba_cry = np.clip(proba_cry, 1e-7, 1.0-1e-7)
        return np.hstack([1.0 - proba_cry, proba_cry])
    
    def predict(self, X_train, threshold = 0.5):
        cry_proba = self.predict_proba(X_train)[:, 1]
        cry = (cry_proba>=threshold).astype(np.int64)
        return cry
    
    def save(self, path: pathlib.Path):
        folder = pathlib.Path(path)
        folder.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.Model, str(path/f"_CNNModel.joblib"))
        self.Model.save(str(folder/"_CNN3Model.keras"))
        converter = tf.lite.TFLiteConverter.from_keras_model(self.Model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_model = converter.convert()
        with open(folder/"_CNN3Model.tflite", "wb") as f:
            f.write(tflite_model)
               
        
        
        
        


    
    
        
        
    
        
        