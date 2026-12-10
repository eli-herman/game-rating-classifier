import pandas as pd

from sklearn.neighbors import KNeighborsClassifier


train = pd.read_csv("data/game_ratings_train.csv")
test = pd.read_csv("data/game_ratings_test.csv")
target_names = pd.read_csv("data/game_ratings_target_names.csv")

# print(train.shape)
# print(test.shape)
# print(target_names)


feature_columns = [
    column for column in train.columns if column not in ["title", "Target", "console"]
]

x_train = train[feature_columns].astype(bool)
y_train = train["Target"]

x_test = test[feature_columns].astype(bool)
y_test = test["Target"]

# print(x_train.shape)
# print(x_test.shape)

knn = KNeighborsClassifier(n_neighbors=11, weights="distance", metric="jaccard")

knn.fit(X=x_train, y=y_train)

predicted = knn.predict(X=x_test)
expected = y_test

# print(predicted[:10])
# print(expected.iloc[:10].to_numpy())

wrong = [
    (int(prediction), int(actual))
    for prediction, actual in zip(predicted, expected)
    if prediction != actual
]

print("Accuracy:", format(knn.score(x_test, y_test), ".2%"))
print("Incorrect predictions:", (predicted != y_test.to_numpy()).sum())

name_lookup = dict(zip(target_names["target_class"], target_names["target_name"]))

predicted_names = [name_lookup[value] for value in predicted]
expected_names = [name_lookup[value] for value in expected]

results = pd.DataFrame(
    {
        "title": test["title"],
        "predicted_rating": predicted,
        "predicted_rating_name": predicted_names,
    }
)

results.to_csv("data/game_ratings_predictions.csv", index=False)

print("Predictions exported to data/game_ratings_predictions.csv")

print(predicted_names[:10])
print(expected_names[:10])
