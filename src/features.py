from sklearn.model_selection import train_test_split

from src.data_utils import build_team_table

TARGET = "won_medal"
CAT = ["team_gender", "discipline", "country_code"]
NUM = ["num_athletes", "num_coaches"]
FEATURES = CAT + NUM
RANDOM_STATE = 42


def get_split(test_size=0.2):
    """Stratified train/test split, identical for every model."""
    df = build_team_table()
    X, y = df[FEATURES], df[TARGET]
    return train_test_split(X, y, test_size=test_size, stratify=y,
                            random_state=RANDOM_STATE)


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = get_split()
    print("train:", X_train.shape, "positive rate:", round(y_train.mean(), 3))
    print("test: ", X_test.shape, "positive rate:", round(y_test.mean(), 3))