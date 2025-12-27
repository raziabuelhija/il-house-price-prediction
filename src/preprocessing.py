import pandas as pd
from typing import Tuple

feature_columns = ["city", "neighborhood", "property_type","rooms", "area_sqm",
                    "floor", "year_built","has_elevator", "has_parking"]
target_columns = "price_ils"
id_columns = "dealID"
date_columns = "deal_date"
limits = {
    "rooms": (1.0, 8.0),           
    "area_sqm": (22.0, 260.0),    
    "floor": (0, 50),             
    "year_built": (1950, 2025),    
    "price_ils": (200_000, 12_000_000)
}

def types(df: pd.DataFrame) -> pd.DataFrame:
    
    df = df.copy()
    for c in ["city","neighborhood", "property_type"]:
        if c in df.columns:
            df[c] = df[c].astype(str).str.strip()
    for c in ["rooms", "area_sqm", "floor", "year_built", "has_elevator", "has_parking", "price"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c],errors='coerce')
    if date_columns in df.columns:
        df[date_columns] = pd.to_datetime(df[date_columns], errors="coerce").dt.date  
    for c in ["has_elevator","has_parking"]:
        if c in df.columns:
            df[c] = df[c].fillna(0).astype(int).clip(0,1)
    return df

def filtering(df: pd.DataFrame) -> pd.DataFrame:
    range_bool = pd.Series(True,index = df.index)
    for col,(left,right) in limits.items:
        if col in df.columns:
            range_bool = range_bool & df[col].between(left,right)
    return df[range_bool]

def clean_and_map_raw(orginal_path: str, new_path: str) -> Tuple[pd.DataFrame,pd.DataFrame]:

    df_raw = pd.read_csv(orginal_path)

    fin_columns = [id_columns,date_columns]+feature_columns+[target_columns]
    df = df_raw[[item for item in fin_columns if item in df_raw.columns]].copy()
    df = types(df)

    required = ["city", "rooms", "area_sqm", target_columns]
    df = df.dropna(subset=[c for c in required if c in df.columns])

    before_filter = len(df)
    df = filtering(df)
    after_filter = before_filter - len(df)

    if id_columns in df.columns:
        df = df.drop_duplicates(subset=[id_columns])
    
    if "neighborhood" in df.columns:
        df["neighborhood"] = df["neighborhood"].fillna("unknown")

    df.to_csv(new_path,index=False,encoding="utf-8-sig")

    df_dropped = pd.DataFrame({"dropped_Items:",[after_filter]})

    return df,df_dropped

"""Convert a single prediction payload (dict) into a 1-row DataFrame
    with the same feature columns and order used during training."""
def build_features_frame(req : dict) -> pd.DataFrame:
    d = {c : req.get(c) for c in feature_columns}
    return pd.DataFrame([d])

