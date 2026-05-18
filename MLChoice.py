# ---------------- Libraries ----------------
import sys
import math
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC


# ---------------- Classes ----------------
class MLChoice:
    def __init__(self, ml, dataset):
        self.ml = ml.lower()
        self.sk_model = None
        self.dataset = dataset
        self.x = None
        self.y = None
        self.xTrain = None
        self.xTest = None
        self.yTrain = None
        self.yTest = None
        self.k = 5
        self.w = None
        self.b = 0.0
        self.learningRate = 0.001
        self.lambdaParam = 0.01
        self.epochs = 1000
        self.labelMap = None
        self.reverseLabelMap = None
        self.yTrainBinary = None

    def fit(self):
        if self.ml == "knn":
            return
        
        elif self.ml == "svm":
            if self.dataset == "Iris.csv":
                print("Error -> Scratch SVM only supports binary datasets.")
                sys.exit(1)

            self.yTrainBinary, self.labelMap = convert_binary(self.yTrain)
            self.reverseLabelMap = {}

            for originalLabel, binaryLabel in self.labelMap.items():
                self.reverseLabelMap[binaryLabel] = originalLabel

            self.w, self.b = svm_classifier(self.xTrain, self.yTrainBinary, self.learningRate, self.lambdaParam, self.epochs)

            return

        else:
            print("Error -> Unsupported ML algorithm.")
            sys.exit(1)


    def predict(self):
        if self.ml == "knn":
            predictions = []

            for x in self.xTest:
                predicted_label = knn_classifier(self.xTrain, self.yTrain, x, self.k)
                predictions.append(predicted_label)

            return predictions
        
        elif self.ml == "svm":
            binaryPredictions = svm_predict_all(self.xTest, self.w, self.b)

            predictions = []

            for label in binaryPredictions:
                predictions.append(self.reverseLabelMap[label])

            return predictions

        else:
            print("Error -> Unsupported ML algorithm.")
            sys.exit(1)


    def skLearn_KNN(self):
        self.sk_model = KNeighborsClassifier(n_neighbors=self.k)
        self.sk_model.fit(self.xTrain, self.yTrain)
        predictions = self.sk_model.predict(self.xTest)
        return list(predictions)

    def skLearn_SVM(self):
        self.sk_model = SVC()
        self.sk_model.fit(self.xTrain, self.yTrain)
        predictions = self.sk_model.predict(self.xTest)
        return list(predictions)


# ---------------- Functions ----------------
# Function to find the euclidian distance
def euclidean_distance(x1, x2):
    distance =0
    for i in range(len(x1)):
        distance += (x1[i] - x2[i])**2
  
    return math.sqrt(distance)


# Function to find knn class
def knn_classifier(X_train, y_train, x_test, k):
    distance =[]

    # Compute the distance from test point to all training points
    for i in range(len(X_train)):
        dist = euclidean_distance(X_train[i], x_test)
        distance.append((dist, y_train[i]))

    # Sort by distance
    distance.sort(key = lambda x: x[0])

    # Select k nearest neighbors
    k_neighbors = distance[:k]

    # Majority class vote
    class_vote = {}
    for _, label in k_neighbors:
        if label in class_vote:
            class_vote[label]+=1
        else:
            class_vote[label] = 1

    # Return the max class
    return max(class_vote, key = class_vote.get)


# Function to determine accuracy
def accuracy_score(actual, predicted):
    correct = 0

    for i in range(len(actual)):
        if actual[i] == predicted[i]:
            correct += 1

    result = (correct / len(actual)) * 100

    return result


# Function to compute svm
def svm_classifier(xTrain, yTrain, learningRate, lambdaParam, epochs):
    numFeatures = len(xTrain[0])

    w = [0.0] * numFeatures
    b = 0.0

    for epoch in range(epochs):
        for i in range(len(xTrain)):
            x_i = xTrain[i]
            y_i = yTrain[i]

            decisionValue = 0.0
            for j in range(numFeatures):
                decisionValue += w[j] * x_i[j]
            decisionValue += b

            if y_i * decisionValue >= 1:
                for j in range(numFeatures):
                    w[j] = w[j] - learningRate * (2 * lambdaParam * w[j])
            else:
                for j in range(numFeatures):
                    w[j] = w[j] - learningRate * (2 * lambdaParam * w[j] - y_i * x_i[j])

                b = b - learningRate * (-y_i)

    return w, b


# Function to predict one for svm
def svm_predict_one(x, w, b):
    score = 0.0

    for j in range(len(x)):
        score += w[j] * x[j]

    score += b

    if score >= 0:
        return 1
    else:
        return -1
    

# Function to predict all for svm
def svm_predict_all(X_test, w, b):
    predictions = []

    for x in X_test:
        prediction = svm_predict_one(x, w, b)
        predictions.append(prediction)

    return predictions


def convert_binary(y):
    labels = sorted(list(set(y)))

    if len(labels) != 2:
        print("Error -> Scratch SVM only supports binary classification.")
        sys.exit(1)

    labelMap = {
        labels[0]: -1,
        labels[1]: 1
    }

    converted = []

    for label in y:
        converted.append(labelMap[label])

    return converted, labelMap


# Function to process data
def data_processing(dataSet):
    # Load iris if its the chosen data set
    if dataSet == "Iris.csv":
        df = pd.read_csv(dataSet)

        # Remove ID column if present
        if "Id" in df.columns:
            df = df.drop(columns=["Id"])

    # Load banknote if its the chosen data set
    elif dataSet == "data_banknote_authentication.txt":
        df = pd.read_csv(dataSet, header=None)

    # Load breast cancer if its the chosen data set
    elif dataSet == "breast-cancer.csv":
        df = pd.read_csv(dataSet)

        if "id" in df.columns:
            df = df.drop(columns=["id"])

        if "diagnosis" in df.columns:
            cols = [col for col in df.columns if col != "diagnosis"] + ["diagnosis"]
            df = df[cols]

    # Exit if no known dataset
    else:
        print("Error -> Unsupported dataset.")
        print("Dataset can be Iris.csv, data_banknote_authentication.txt, or breast-cancer.csv")
        sys.exit(1)

    # Return the loaded data set
    return df
   

# Function to split training data
def data_split(df):
    x = df.iloc[:, :-1].values.tolist()
    y = df.iloc[:, -1].values.tolist()

    combinedData = list(zip(x, y))
    split= int(0.7 * len(combinedData))
    trainSet = combinedData[:split]
    testSet = combinedData[split:]
    trainX, trainY = zip(*trainSet)
    testX, testY = zip(*testSet)

    # Convert tuples back to lists
    xTrain = list(trainX)
    yTrain = list(trainY)
    xTest = list(testX)
    yTest = list(testY)

    return x, y, xTrain, yTrain, xTest, yTest


# Function to get user input
def user_input():
    algorithm = None
    dataSet = None

    if len(sys.argv) != 3:
        print("Error -> Invalid number of arguments.\n")
        print("Usage -> python MLChoice.py <ML> <DataSet> \n")
        sys.exit(1)    

    else:
        algorithm = sys.argv[1].lower()
        dataSet = sys.argv[2]

    return algorithm, dataSet


# Main function
if __name__ == "__main__":
    algorithm, dataSet = user_input()
    model = MLChoice(algorithm, dataSet)
    df = data_processing(model.dataset)
    model.x, model.y, model.xTrain, model.yTrain, model.xTest, model.yTest = data_split(df)

    model.fit()
    scratchPredictions = model.predict()

    if model.ml.lower() == "knn":
        sklearnPredictions = model.skLearn_KNN()

    elif model.ml.lower() == "svm":
        sklearnPredictions = model.skLearn_SVM()

    else:
        print("Error -> Unsupported ML algorithm.")
        sys.exit(1)

    if len(scratchPredictions) > 0:
        scratchAccuracy = accuracy_score(model.yTest, scratchPredictions)
    
    else:
        scratchAccuracy = 0.0
    
    sklearnAccuracy = accuracy_score(model.yTest, sklearnPredictions)

    print(f"DataSet: {model.dataset}")
    print(f"Machine Learning Algorithm Chosen: {model.ml}")
    print(f"Accuracy of Training (Scratch): {scratchAccuracy:.2f}%")
    print(f"Accuracy of ScikitLearn Function: {sklearnAccuracy:.2f}%\n")

    if len(model.xTest) > 0 and len(scratchPredictions) > 0:
        print(f"Prediction Point: {model.xTest[0]}")
        print(f"Predicted Class: {scratchPredictions[0]}")
        print(f"Actual Class: {model.yTest[0]}")