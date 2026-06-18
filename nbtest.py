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

# part (1), check sklearn.preprocessing.LabelEncoder,
# part (1), check sklearn.naive_bayes.CategoricalNB

# part (2), check sklearn.model_selection.train_test_split
# part (2), check sklearn.metrics.confusion_matrix
# part (2), check sklearn.model_selection.cross_val_score

