import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer

dataset = load_breast_cancer()

sns.set_style("dark")
import matplotlib as mpl
mpl.rcParams.update({'figure.figsize': (10, 6), 'figure.dpi': 100})

print('target variables: ', dataset.target_names)

(unique, counts) = np.unique(dataset.target, return_counts=True )
print('unique values: ', unique)
print('counts: ', counts)
sns.countplot(x=dataset.target)
plt.title('Distribution of Target Variable')

sns.barplot(x=dataset.feature_names, y=dataset.data.mean(axis=0))
plt.title("Target variable counts in dataset")
plt.show()