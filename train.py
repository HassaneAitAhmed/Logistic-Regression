import numpy as np
from sklearn.model_selection import train_test_split
from sklearn import datasets
from reg import logisiticregression

def apply_threshold(probs, threshold):
    return np.array([1 if p >= threshold else 0 for p in probs])

def find_best_threshold(model, X_test, Y_test):

    probs = model.predict_proba(X_test)

    best_threshold = 0
    best_acc = 0

    for t in np.arange(0.1, 0.9, 0.01):

        preds = apply_threshold(probs, t)
        acc = np.sum(preds == Y_test) / len(Y_test)

        if acc > best_acc:
            best_acc = acc
            best_threshold = t

    return best_threshold, best_acc


def NormalizingTheFeatures(X1,X2):
    mean = np.mean(X1, axis=0)
    std = np.std(X1, axis=0)

    X_train  = (X1-mean) / std
    X_test = (X2-mean) /std

    return X_train , X_test


bc = datasets.load_breast_cancer()
X,Y = bc.data , bc.target

X_train , X_test , Y_train, Y_test = train_test_split(X,Y, test_size=0.2,random_state=1000)

X_train, X_test = NormalizingTheFeatures(X_train,X_test)

tests = logisiticregression()
tests.fit(X_train,Y_train)
Y_pred = tests.predection(X_test)

def accuracy(Y_pred, Y_test):
    return np.sum(Y_pred == Y_test) / len(Y_test)

best_threshold, best_acc = find_best_threshold(tests, X_test, Y_test)

print("Best threshold:", best_threshold)
print("Best accuracy :", best_acc)
