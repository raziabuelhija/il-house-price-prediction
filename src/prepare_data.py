from src.preprocessing import clean_and_map_raw

def main():
    raw = "data/israel_housing_10k.csv"
    out = "data/clean_israel_housing.csv"
    df_clean, df_dropped = clean_and_map_raw(raw, out)
    print("Saved clean file to:", out)
    print("Clean shape:", df_clean.shape)
    print(df_clean.head(5))
    print("\nDropped summary:\n", df_dropped)

if __name__ == "__main__":
    main()
