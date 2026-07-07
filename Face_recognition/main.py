import numpy as np
import os
from PIL import Image
from matplotlib import pyplot as plt

FOLDER = "./Dataset/"
FILES = os.listdir(FOLDER)
TEST_DIR = "./Testset/"

def load_images_train_and_test(TEST):
    # Step 1: Open the test image file and convert it to a numpy array, then flatten it
    test=np.asarray(Image.open(TEST)).flatten()
    # Initialize an empty list to hold training images
    train=[]
    # Iterate over all filenames in the training directory
    for name in FILES:
        # Open each training image file, convert it to a numpy array, flatten it, and append to the train list
        train.append(np.asarray(Image.open(FOLDER + name)).flatten())
    # Convert the list of training images to a numpy array
    train= np.array(train)
    # Return the flattened test image and the numpy array of flattened training image
    return test,train
   
def normalize(test,train):
    # Calculate the mean along the columns (axis=0) of the training data
    mean = np.mean(train, axis = 0)
    # Subtract the mean from each data point in the test set
    normalized_test = test - mean
    # Subtract the mean from each data point in the training set
    normalized_train = train - mean
    # Return the normalized test and training sets
    return normalized_test,normalized_train
    

def svd_function(images):
    # Compute SVD of the input matrix
    u , s, vh = np.linalg.svd(images, full_matrices = False)
    # Return the results
    return u, s, vh
    

def project_and_calculate_weights(img,u):
    # Perform element-wise multiplication between img and u
    return np.multiply(u, img)
    

def predict(test, train):
    # Subtract each column of train by the test face (reshaped to a column vector)
    train = train - test.reshape(test.size, 1)
    # Calculate the Euclidean norm (magnitude) along the columns of the modified train array
    index = np.argmin(np.linalg.norm(train, axis=0))
    # Return the index of the most similar face in the train dataset
    return index


def plot_face(tested,predicted):
    # Create a new figure
    fig = plt.figure()
    # Define the number of rows and columns for subplot arrangement
    rows = 2
    cols = 2
    # Add the subplot for the tested image
    fig.add_subplot(rows , cols , 1)
    plt.imshow(tested)
    plt.axis('off') # Turn off axis
    plt.title("tested")# Set title for the subplot
    # Add the subplot for the predicted image
    fig.add_subplot(rows, cols , 2)
    plt.imshow(predicted)
    plt.axis('off')# Turn off axis
    plt.title("predicted") # Set title for the subplot
    # Show the plot
    plt.show()

    pass

if __name__ == "__main__":
    true_predicts=0
    all_predicts=0
    for TEST_FILE in os.listdir(TEST_DIR):
        # Loading train and test
        test,train=load_images_train_and_test(TEST_DIR+TEST_FILE)

        # Normalizing train and test
        test,train=normalize(test,train)
        test=test.T
        train=train.T
        test = np.reshape(test, (test.size, 1))

        # Singular value decomposition
        u,s,v=svd_function(train)

        # Weight for test
        w_test=project_and_calculate_weights(test,u)
        w_test=np.array(w_test, dtype='int8').flatten()

        # Weights for train set
        w_train=[]
        for i in range(train.shape[1]):
            w_i=project_and_calculate_weights(np.reshape(train[:, i], (train[:, i].size, 1)),u)
            w_i=np.array(w_i, dtype='int8').flatten()
            w_train.append(w_i)
        w_train=np.array(w_train).T

        # Predict 
        index_of_most_similar_face=predict(w_test,w_train)

        # Showing results
        print("Test : "+TEST_FILE)
        print(f"The predicted face is: {FILES[index_of_most_similar_face]}")
        print("\n***************************\n")

        # Calculating Accuracy
        all_predicts+=1
        if FILES[index_of_most_similar_face].split("-")[0]==TEST_FILE.split("-")[0]:
            true_predicts+=1
            # Plotting correct predictions 
            plot_face(Image.open(TEST_DIR+TEST_FILE),Image.open(FOLDER+FILES[index_of_most_similar_face]))
        else:
            # Plotting wrong predictions
            plot_face(Image.open(TEST_DIR+TEST_FILE),Image.open(FOLDER+FILES[index_of_most_similar_face]))

    # Showing Accuracy
    accuracy=true_predicts/all_predicts
    print(f'Accuracy : {"{:.2f}".format(accuracy*100)} %')
        
    
