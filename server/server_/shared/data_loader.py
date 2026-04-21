import pandas as pd
import numpy as np
import os

FEATURE_COLS = [
    "flow_duration", "Header_Length", "Protocol Type", "Duration", "Rate", "Srate", "Drate",
    "fin_flag_number", "syn_flag_number", "rst_flag_number", "psh_flag_number", "ack_flag_number", 
    "ece_flag_number", "cwr_flag_number", "ack_count", "syn_count", "fin_count", "urg_count", 
    "rst_count", "HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC", "TCP", "UDP", "DHCP", 
    "ARP", "ICMP", "IPv", "LLC", "Tot sum", "Min", "Max", "AVG", "Std", "Tot size", "IAT", 
    "Number", "Magnitue", "Radius", "Covariance", "Variance", "Weight"
]

ZERO_DAY_CLASSES = ["XSS", "Sql", "CommandInjection", "Uploading_Attack"]

def load_sdp_dataset(split_name: str, remove_zero_days: bool = False, only_zero_days: bool = False) -> pd.DataFrame:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(base_dir, "../data", split_name, f"{split_name}.csv")
    path = os.path.abspath(path)
    
    print(f"[SDP Data] Loading dataset: {path}")
    
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        print(f"[SDP Error] ❌ File not found at: {path}")
        return pd.DataFrame()
    
    df.columns = df.columns.str.strip()
    
    if "label" in df.columns:
        pattern = '|'.join(ZERO_DAY_CLASSES)
        
        if remove_zero_days:
            df = df[~df['label'].str.contains(pattern, case=False, na=False)]
            
        if only_zero_days:
            df = df[df['label'].str.contains(pattern, case=False, na=False)]
            
        df["label_bin"] = df["label"].apply(lambda x: 0 if "BenignTraffic" in str(x) else 1)
    
    for col in FEATURE_COLS:
        if col not in df.columns:
            df[col] = 0
        else:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            
    df[FEATURE_COLS] = df[FEATURE_COLS].fillna(0)
    return df

def get_balanced_sample(df: pd.DataFrame, n_per_class: int = 2000):
    if df.empty: return pd.DataFrame()
    
    g = df.groupby("label_bin")
    try:
        if 0 not in g.groups:
            return g.get_group(1).sample(n=min(len(g.get_group(1)), n_per_class * 2), replace=True).reset_index(drop=True)
            
        return pd.concat([
            g.get_group(0).sample(n=min(len(g.get_group(0)), n_per_class), replace=True),
            g.get_group(1).sample(n=min(len(g.get_group(1)), n_per_class), replace=True)
        ]).sample(frac=1).reset_index(drop=True)
    except:
        return df.sample(min(len(df), n_per_class*2))