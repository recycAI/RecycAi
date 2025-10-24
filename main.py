import predictions
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.utils import load_img, img_to_array



# Resimleri normalize etmek (0-255 → 0-1 aralığına çekmek)
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,  # %20'sini doğrulama için ayır
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.2,
    horizontal_flip=True
)

# Eğitim verileri
train_generator = train_datagen.flow_from_directory(
    'data/train',         # klasör yolu
    target_size=(128,128), # resimleri sabitle
    batch_size=32,         # 32'lik gruplarla oku
    class_mode='categorical', # 4 sınıf var
    subset='training'
)

# Doğrulama verileri
val_generator = train_datagen.flow_from_directory(
    'data/train',
    target_size=(128,128),
    batch_size=32,
    class_mode='categorical',
    subset='validation'
)

print("Sınıf isimleri:", train_generator.class_indices)

# CNN modelimizi oluşturuyoruz
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(128,128,3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),

    Dense(5, activation='softmax')  # 6 sınıf olduğu için çıkış 6
])

# Modeli derleme
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# Modeli eğitme
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=20  # 20 tur boyunca eğitim yapacak
)


plt.plot(history.history['accuracy'], label='Eğitim Başarımı')
plt.plot(history.history['val_accuracy'], label='Doğrulama Başarımı')
plt.legend()
plt.title("Model Başarımı")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.show()

model.save('waste_classifier_model.h5')
print("Model başarıyla kaydedildi!")

# test etmek istediğin fotoğrafın yolu:
img_path = "data/ornek.jpeg"

img = load_img(img_path, target_size=(128, 128))
img_array = img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

# class_indices sözlüğünü tersine çevir
class_indices = train_generator.class_indices
classes = {v: k for k, v in class_indices.items()}

# Resmi modelle tahmin et
predictions = model.predict(img_array)

# Tahmini sınıfı al
predicted_class = classes[np.argmax(predictions[0])]
print("Tahmin edilen sınıf:", predicted_class)

