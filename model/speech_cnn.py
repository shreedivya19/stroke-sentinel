def build_speech_cnn(input_dim=13):
    import tensorflow as tf
    x=tf.keras.Input(shape=(input_dim,),name='speech_features'); y=tf.keras.layers.Reshape((input_dim,1))(x)
    y=tf.keras.layers.Conv1D(16,3,padding='same',activation='relu')(y); y=tf.keras.layers.GlobalAveragePooling1D()(y)
    y=tf.keras.layers.Dense(16,activation='relu')(y); out=tf.keras.layers.Dense(1,activation='sigmoid')(y)
    m=tf.keras.Model(x,out); m.compile(optimizer='adam',loss='binary_crossentropy',metrics=['AUC']); return m
