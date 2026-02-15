import numpy as np




def sigmod(x):
    x = np.clip(x, -400, 400)
    return 1/(1+np.exp(-x))

class logisiticregression():

    def __init__(self, lr= 0.01, n_iterations = 10000, lambda_reg = 0.01):
        self.lr= lr
        self.iterations = n_iterations
        self.weight = 0
        self.bias = 0
        self.lambda_reg = lambda_reg

    def fit(self , X ,Y):
        n_samples , n_features = X.shape
        self.weight = np.zeros(n_features)
        self.bias = 0

        for _ in range(self.iterations):
            linear_predection = np.dot(X, self.weight) + self.bias
            predections = sigmod(linear_predection)
            loss = (-np.mean(Y*np.log(predections + 1e-15)+(1-Y)*np.log(1-predections+1e-15)))
            dw = (1/n_samples) * np.dot(X.T , (predections - Y)) + (self.lambda_reg / n_samples) * self.weight
            db = 1/n_samples * np.sum(predections - Y)

            self.weight = self.weight - self.lr * dw
            self.bias = self.bias - self.lr * db


    def predection(self,X,threshold=0.45):
        linear_predection = np.dot(X, self.weight) + self.bias
        predections = sigmod(linear_predection)
        predct_class = [0 if y <= threshold else 1 for y in predections]
        return predct_class

    def predict_proba(self, X):
        linear_prediction = np.dot(X, self.weight) + self.bias
        return sigmod(linear_prediction)