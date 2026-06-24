from sklearn.neighbors import KNeighborsClassifier
import joblib
X=[
    [20,8],
    [22,7],
    [25,6],
    [40,1],
    [45,2],
    [50,1]
]

y=[1,1,1,0,0,0]

model=KNeighborsClassifier(n_neighbors=4)

model.fit(X,y)


joblib.dump(model,"fit_knn.pkl")