from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, Dropout, Concatenate, Input
from tensorflow.keras.models import Model


def build_multimodal_model(num_handcrafted_features, num_classes=6):

    # Image branch
    image_input = Input(shape=(224, 224, 3))
    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        pooling="avg"
    )
    base_model.trainable = False

    img_features = base_model(image_input)

    # Handcrafted branch
    feature_input = Input(shape=(num_handcrafted_features,))

    # Fusion
    combined = Concatenate()([img_features, feature_input])
    x = Dense(256, activation="relu")(combined)
    x = Dropout(0.5)(x)
    x = Dense(128, activation="relu")(x)

    output = Dense(num_classes, activation="softmax")(x)

    model = Model(
        inputs=[image_input, feature_input],
        outputs=output
    )

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model