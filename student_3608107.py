############ CODE BLOCK 0 ################
# ^ DO NOT CHANGE THIS LINE


# Import everything in one cell
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Note: if this gives you errors, then scroll down to the section on environments

############ CODE BLOCK 1 ################
# ^ DO NOT CHANGE THIS LINE

#Implement your method here
def hello(word):
    return f"Hello {word.capitalize()}!"

############ CODE BLOCK 2 ################
# ^ DO NOT CHANGE THIS LINE 

def roll_array(array, steps, direction='left'):
    '''Roll the contents of a 1D array, "steps" steps in the given direction, wrapping around. '''

    if direction == 'left':
        rolled_array = np.roll(array, -steps)

    else:
        rolled_array = np.roll(array, steps)

    return rolled_array

############ CODE BLOCK 3 ################
# ^DO NOT CHANGE THIS LINE

#Implement your method here
def surface_class(frame, min_surface):
    ''' Return the class labels of all rows with a surface >= least min_surface '''

    surface_area = frame['height'] * frame['width']

    labels = frame.loc[surface_area >= min_surface, 'class_labels']

    return labels

############ CODE BLOCK 4 ################
# ^ DO NOT CHANGE THIS LINE

def generate_data(
    amount=100, proportion=0.7, # By default we want 70% class a, 30% class b
    signal_a_height=5, signal_a_width=10, a_noise=2,
    signal_b_height=4, signal_b_width=6, b_noise=3,
    random_state=42  # by default, always generate the same data
):
    if random_state is not None:
        np.random.seed(random_state)

    # Calculate how many instances of each class to generate
    a_amount = int(amount * proportion)
    b_amount = amount - a_amount

    # Generate instances of class a
    # The height and width are the sum of signal + noise
    a_height = signal_a_height + (np.random.randn(a_amount) * a_noise)
    a_width = signal_a_width + (np.random.randn(a_amount) * a_noise)
    a_labels = np.full(a_amount, 'a')

    # Do the same for b
    b_height = signal_b_height + (np.random.randn(b_amount) * b_noise)
    b_width = signal_b_width + (np.random.randn(b_amount) * b_noise)
    b_labels = np.full(b_amount, 'b')

    # Wrap it up in a nice dataframe
    df = pd.DataFrame({
        'height': np.concatenate([a_height, b_height]),
        'width': np.concatenate([a_width, b_width]),
        'label': np.concatenate([a_labels, b_labels])
    })
    return df

############ CODE BLOCK 5 ################
#^ DO NOT CHANGE THIS LINE

class OneNearestNeighborClassifier:
    def __init__(self):
        self.y_train = None
        self.x_train = None

    def fit(self, x_train, y_train):
        """ To fit, we just store the entire training data. """
        self.x_train = x_train
        self.y_train = y_train

    def distance(self, a, b):
        """ Return the Euclidean distance between point a and b """
        return np.sqrt(np.sum((a - b)**2))

    def predict(self, x_test):
        """ Predict the label of test instances 

        For each test instance, find the nearest point in the training set.
        Then return a list of the labels of the nearest points that you found.
        """
        prediction = []


        test_data = x_test.values if isinstance(x_test, pd.DataFrame) else x_test
        train_data = self.x_train.values if isinstance(self.x_train, pd.DataFrame) else self.x_train
        train_labels = self.y_train.values if isinstance(self.y_train, (pd.DataFrame, pd.Series)) else self.y_train

        for test_point in test_data:
            distances = np.sqrt(np.sum((train_data - test_point)**2, axis=1))
            nearest_index = np.argmin(distances)
            predicted_label = train_labels[nearest_index]
            prediction.append(predicted_label)

        if isinstance(x_test, pd.DataFrame):
            return pd.Series(prediction)
        return np.asarray(prediction)

