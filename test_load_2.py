import tensorflow as tf

class PatchedNormalization(tf.keras.layers.Normalization):
    def load_own_variables(self, store):
        try:
            super().load_own_variables(store)
        except ValueError as e:
            print("Ignored ValueError in Normalization:", e)

tf.keras.utils.get_custom_objects()['Normalization'] = PatchedNormalization

model = tf.keras.models.load_model('outputs/best_model.keras', compile=False)
print('Loaded!')
