import numpy
import pandas
import sklearn.preprocessing
import sklearn.model_selection
import sklearn.naive_bayes
import sklearn.metrics

df = pandas.read_csv('breast-cancer.csv')
df.info()
df['class'].value_counts()
df.age.value_counts()

encoders = {} #classifiers do not use 'string' data, transformation is required

data = numpy.zeros(df.shape, dtype=int)

for col in df.columns:
    encoders[col] = sklearn.preprocessing.LabelEncoder()
    #classifiers do not use 'string' data, transformation is required
    idx = df.columns.get_loc(col) #indeks kolumny
    data[:,idx] = encoders[col].fit_transform(df[col])
    #print(encoders[col].classes_)

#print(data)
y = data[:,0]   #first column, all rows
X = data[:,1:]  #second and other columns, all rows

X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y, test_size = 0.2)

model = sklearn.naive_bayes.CategoricalNB()

model.fit(X_train, y_train) #training

y_predicted = model.predict(X_test)

cm = sklearn.metrics.confusion_matrix(y_test, y_predicted)
print(cm)

model = sklearn.naive_bayes.CategoricalNB()
cv_results = sklearn.model_selection.cross_val_score(model, X, y, cv=5, scoring="accuracy")
print(cv_results)
cv_results = sklearn.model_selection.cross_val_score(model, X, y, cv=5, scoring="recall")
print(cv_results)
