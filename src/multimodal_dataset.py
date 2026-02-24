import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array

IMG_SIZE = (224, 224)


def load_image(path):
    img = load_img(path, target_size=IMG_SIZE)
    img = img_to_array(img)
    img = preprocess_input(img)
    return img


def make_dataset(df, labels, selected_features, num_classes, batch_size=32):

    img_paths = df["image_path"].values
    handcrafted = df[selected_features].values.astype("float32")

    def generator():
        for i in range(len(df)):
            img = load_image(img_paths[i])
            feats = handcrafted[i]
            yield (img, feats), labels[i]

    return tf.data.Dataset.from_generator(
        generator,
        output_signature=(
            (
                tf.TensorSpec(shape=(224, 224, 3), dtype=tf.float32),
                tf.TensorSpec(shape=(len(selected_features),), dtype=tf.float32),
            ),
            tf.TensorSpec(shape=(num_classes,), dtype=tf.float32),
        ),
    ).batch(batch_size).prefetch(tf.data.AUTOTUNE)