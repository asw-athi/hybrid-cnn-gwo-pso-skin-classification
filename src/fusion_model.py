from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, Dropout, Concatenate, Input
from tensorflow.keras.models import Model

NUM_CLASSES = 6

def build_fusion(num_features):

    img_input = Input(shape=(224,224,3))
    base = MobileNetV2(weights="imagenet", include_top=False, pooling="avg")
    base.trainable = False

    img_feat = base(img_input)

    feat_input = Input(shape=(num_features,))

    merged = Concatenate()([img_feat, feat_input])
    x = Dense(256, activation="relu")(merged)
    x = Dropout(0.5)(x)
    x = Dense(128, activation="relu")(x)
    output = Dense(NUM_CLASSES, activation="softmax")(x)

    model = Model([img_input, feat_input], output)
    model.compile("adam", "categorical_crossentropy", metrics=["accuracy"])
    return model