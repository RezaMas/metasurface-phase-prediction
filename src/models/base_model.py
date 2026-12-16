# Reza Masoudian
# 22/01/2025





import tensorflow as tf
from tensorflow.keras import layers, Model
import numpy as np




class BaseMetalensModel:
    """Base class for metalens neural network models."""
    
    def __init__(self, input_dim=4, learning_rate=None, batch_size=None):
        """
        Initialize the base metalens model.

        Args:
            input_dim (int): Number of input features
                (diameter, height, period, incident_angle)
            learning_rate (float): Initial learning rate for optimizer
            batch_size (int): Size of batches for training
        """
        self.input_dim = input_dim
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.model = self._build_model()
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

    def _build_model(self):
        """
        Build the neural network architecture.
        """
        # Input layer
        inputs = layers.Input(shape=(self.input_dim,))
        
        # First block with wider layers for feature learning
        x = layers.Dense(256)(inputs) # This is our first actual layer of neurons, and it has 256 neurons.
        x = layers.ReLU()(x) 
        x = layers.Dropout(0.1)(x) 
        
        # Middle blocks with decreasing width
        x = layers.Dense(128)(x)
        x = layers.ReLU()(x)
        x = layers.Dropout(0.1)(x)

        x = layers.Dense(64)(x)
        x = layers.ReLU()(x)
        
        

        # Output branches
        # Amplitude branch (0 to 1)
        amplitude = layers.Dense(32)(x)
        amplitude = layers.ReLU()(amplitude)
        amplitude = layers.Dense(1, activation='sigmoid', name='amplitude')(amplitude) # 'sigmoid' function takes any real value as input and outputs values in the range of 0 to 1
        
        # Phase branch - now predicts sin and cos components instead of direct phase
        phase_features = layers.Dense(32)(x)
        phase_features = layers.ReLU()(phase_features)
        # Predict sin and cos of phase 
        phase_sin = layers.Dense(1, activation='tanh', name='phase_sin')(phase_features) # The tanh (hyperbolic tangent) activation function, outputs values between -1 and 1
        phase_cos = layers.Dense(1, activation='tanh', name='phase_cos')(phase_features)
        
        magnitude = layers.Lambda(
            lambda x: tf.sqrt(tf.square(x[0]) + tf.square(x[1]) + 1e-6) 
        )([phase_sin, phase_cos])
        

        normalized_sin = layers.Lambda(
            lambda x: x[0] / x[1]
        )([phase_sin, magnitude])

        normalized_cos = layers.Lambda(
            lambda x: x[0] / x[1]
        )([phase_cos, magnitude])
    
        # Combine normalized sin and cos
        phase_components = layers.Concatenate()([normalized_sin, normalized_cos])

        
        
        return Model(inputs=inputs, outputs=[amplitude, phase_components])

    def normalize_inputs(self, inputs):
        """
        Normalize input features from tensor format.

        Args:
            inputs: Tensor of shape (batch_size, input_dim) containing:
                    [diameter, height, period, incident_angle]
        Returns:
            Normalized tensor of same shape
        """

        # Convert tensor to numpy if it isn't already
        if isinstance(inputs, tf.Tensor):
            inputs = inputs.numpy()

        
        normalized = np.copy(inputs).astype(np.float64)

        # Normalize each feature using array indexing
        normalized[:, 0] = inputs[:, 0] / inputs[:, 2]  
        normalized[:, 1] = (inputs[:, 1] - 100) / (800 - 100)  # height normalized to [0,1]
        normalized[:, 2] = (inputs[:, 2] - 280) / (430 - 280)  # period normalized to [0,1]
        normalized[:, 3] = inputs[:, 3] / 180.0  

        # Guard against this class of bug recurring silently: a dtype
        # truncation (or any other collapse) that zeroes out the inputs
        # must crash training, not fit a mean on garbage.
        if not np.issubdtype(normalized.dtype, np.floating):
            raise TypeError(
                f"normalize_inputs produced non-floating dtype {normalized.dtype}; "
                "inputs would be truncated instead of scaled."
            )
        if np.all(normalized == 0):
            raise ValueError(
                "normalize_inputs produced an all-zero array — inputs carry no "
                "signal. This previously happened from int dtype truncation; "
                "treat this as a bug, not valid data."
            )

        return tf.convert_to_tensor(normalized, dtype=tf.float32)


    def call(self, inputs, training=False):
        """
        Forward pass through the model.

        Args:
            inputs: Tensor from data_loader of shape (batch_size, input_dim)
            training: Passed through to the underlying Keras model so
                Dropout behaves correctly (active during training, a
                no-op otherwise). Leave False (default) for
                validation/test/inference calls.
        Returns:
            List of [amplitude, phase_components]
        """
        normalized_inputs = self.normalize_inputs(inputs)
        return self.model(normalized_inputs, training=training)

    def convert_phase_components_to_angle(self, phase_components):
        """
        Convert sin and cos components to phase angle.
    
        Args:
            phase_components: Tensor with shape (..., 2) containing [sin, cos] values
        
        Returns:
            Phase angle in radians
        """
        sin_val = phase_components[..., 0] # phase_components is the output of model
        cos_val = phase_components[..., 1]
    
        phase = tf.math.atan2(sin_val, cos_val)
    
        # Ensure phase is in [0, 2π] range
        phase = tf.where(phase < 0, phase + 2 * np.pi, phase)
    
        return phase

    def summary(self):
        """Print model summary."""
        return self.model.summary()