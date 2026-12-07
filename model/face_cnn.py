"""TensorFlow dual-branch CNN definition; instantiate only when TensorFlow is installed."""
def build_face_cnn(input_dim=32):
    import tensorflow as tf
    x=tf.keras.Input(shape=(input_dim,),name='face_features')
    y=tf.keras.layers.Reshape((input_dim,1))(x)
    y=tf.keras.layers.Conv1D(16,3,activation='relu')(y); y=tf.keras.layers.GlobalAveragePooling1D()(y)
    y=tf.keras.layers.Dense(16,activation='relu')(y); out=tf.keras.layers.Dense(1,activation='sigmoid')(y)
    model=tf.keras.Model(x,out); model.compile(optimizer='adam',loss='binary_crossentropy',metrics=['AUC']); return model
