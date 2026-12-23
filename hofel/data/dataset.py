import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import MinMaxScaler


def _compute_holiday_run_features(is_holiday_arr):
    """
    연속 공휴일 런 분석.
    returns:
      run_len  : 해당 공휴일이 속한 연속 런 길이 (비공휴일=0)
      pos_norm : 런 내 위치 0~1 (비공휴일=0)
    """
    n = len(is_holiday_arr)
    run_len  = np.zeros(n, dtype=np.float32)
    pos_norm = np.zeros(n, dtype=np.float32)

    i = 0
    while i < n:
        if is_holiday_arr[i] == 1:
            j = i
            while j < n and is_holiday_arr[j] == 1:
                j += 1
            length = j - i
            for k in range(i, j):
                run_len[k]  = float(length)
                pos_norm[k] = (k - i + 1) / float(length)
            i = j
        else:
            i += 1
    return run_len, pos_norm


class AirportDataset(Dataset):
    def __init__(self, features, d_raw, seq_len=14, pred_len=7,
                 sample_weights=None, residual_lag=0):
        self.features     = features
        self.d_raw        = d_raw
        self.seq_len      = seq_len
        self.pred_len     = pred_len
        self.residual_lag = residual_lag  # 0=비활성, 7=y_{t-7} 잔차
        n = len(features) - seq_len - pred_len + 1
        self.sample_weights = (sample_weights if sample_weights is not None
                               else np.ones(n, dtype=np.float32))

    def __len__(self):
        return len(self.features) - self.seq_len - self.pred_len + 1

    def __getitem__(self, idx):
        x = self.features[idx: idx + self.seq_len]
        y = self.features[idx + self.seq_len: idx + self.seq_len + self.pred_len, :2]
        if self.residual_lag > 0:
            # lag = y_{t-lag} ~ y_{t-lag+pred_len-1} (scaled space)
            lag_start = idx + self.seq_len - self.residual_lag
            lag = self.features[lag_start: lag_start + self.pred_len, :2]
            y = y - lag   # residual target
        d = self.d_raw[idx + self.seq_len: idx + self.seq_len + self.pred_len]
        w = self.sample_weights[idx]
        return (torch.FloatTensor(x), torch.FloatTensor(y),
                torch.FloatTensor(d), torch.tensor(w, dtype=torch.float32))

    def get_oversample_weights(self, pre_window=3, post_window=3, mult=2.0):
        """
        WeightedRandomSampler용 샘플 가중치.
        prediction window에 holiday-related 날이 하나라도 있으면 mult배.
        """
        weights = np.ones(len(self), dtype=np.float32)
        for i in range(len(self)):
            d = self.d_raw[i + self.seq_len: i + self.seq_len + self.pred_len]
            if np.any((d >= -pre_window) & (d <= post_window)):
                weights[i] = mult
        return weights


def load_airport_data(code, config, extra_holiday_feats=None):
    # extra_holiday_feats 미지정 시 config에서 자동 감지
    if extra_holiday_feats is None:
        extra_holiday_feats = getattr(config, 'use_expanded_feats', False)
    path = os.path.join(config.data_dir, 'airport_data', f'{code}.csv')
    df   = pd.read_csv(path, parse_dates=['date'])
    df   = df.sort_values('date').reset_index(drop=True)

    train = df[df['date'] <= pd.Timestamp(config.train_end)].copy()
    val   = df[(df['date'] > pd.Timestamp(config.train_end)) &
               (df['date'] <= pd.Timestamp(config.val_end))].copy()
    test  = df[df['date'] > pd.Timestamp(config.val_end)].copy()

    scaler = MinMaxScaler()
    pax_cols = ['pax_dep', 'pax_arr']
    scaler.fit(train[pax_cols].values)

    pre_w  = getattr(config, 'pre_window',  3)
    post_w = getattr(config, 'post_window', 3)

    # 전체 df 기준으로 연속 공휴일 런 계산 (split 간 경계 무관하게)
    run_len_all, pos_norm_all = _compute_holiday_run_features(df['is_holiday'].values)
    df = df.copy()
    df['_run_len']  = run_len_all
    df['_pos_norm'] = pos_norm_all

    def make_features(split_df):
        arr   = split_df.copy()
        arr[pax_cols] = scaler.transform(arr[pax_cols].values)
        d_raw = arr['d_to_holiday'].values
        d_max = np.abs(d_raw).max() + 1e-8

        feats = arr[['pax_dep', 'pax_arr', 'day_of_week',
                     'is_weekend', 'is_holiday', 'd_to_holiday']].copy()
        feats['day_of_week']  = feats['day_of_week'] / 6.0
        feats['d_to_holiday'] = feats['d_to_holiday'] / d_max

        # 기본 확장: is_pre, is_post (extra_holiday_feats=True 또는 use_expanded_feats)
        if extra_holiday_feats:
            feats['is_pre_holiday']  = ((d_raw >= -pre_w) & (d_raw < 0)).astype(np.float32)
            feats['is_post_holiday'] = ((d_raw > 0) & (d_raw <= post_w)).astype(np.float32)

            # 확장 feature (use_expanded_feats)
            use_exp = getattr(config, 'use_expanded_feats', False)
            if use_exp:
                run_max = arr['_run_len'].max() + 1e-8
                feats['run_len_norm']    = (arr['_run_len'] / run_max).values
                feats['pos_in_run']      = arr['_pos_norm'].values
                feats['is_long_holiday'] = (arr['_run_len'] >= 3).astype(np.float32).values
                feats['is_weekend_hol']  = ((arr['is_holiday'] == 1) &
                                            (arr['is_weekend'] == 1)).astype(np.float32).values

        return feats.values.astype(np.float32), arr['d_to_holiday'].values.astype(np.float32)

    # split_df에 _run_len, _pos_norm이 들어가려면 df를 기준으로 다시 split
    train_df = df[df['date'] <= pd.Timestamp(config.train_end)].copy()
    val_df   = df[(df['date'] > pd.Timestamp(config.train_end)) &
                  (df['date'] <= pd.Timestamp(config.val_end))].copy()
    test_df  = df[df['date'] > pd.Timestamp(config.val_end)].copy()

    # pax scale은 train 기준이지만 split별로 transform
    train_df[pax_cols] = scaler.transform(train_df[pax_cols].values)
    val_df[pax_cols]   = scaler.transform(val_df[pax_cols].values)
    test_df[pax_cols]  = scaler.transform(test_df[pax_cols].values)

    # make_features를 이미 scaled된 df로 다시 정의
    def _feats(split_df):
        d_raw = split_df['d_to_holiday'].values
        d_max = np.abs(d_raw).max() + 1e-8

        cols = ['pax_dep', 'pax_arr', 'day_of_week', 'is_weekend', 'is_holiday', 'd_to_holiday']
        f = split_df[cols].copy()
        f['day_of_week']  = f['day_of_week'] / 6.0
        f['d_to_holiday'] = f['d_to_holiday'] / d_max

        if extra_holiday_feats:
            f['is_pre_holiday']  = ((d_raw >= -pre_w) & (d_raw < 0)).astype(np.float32)
            f['is_post_holiday'] = ((d_raw > 0) & (d_raw <= post_w)).astype(np.float32)

            use_exp = getattr(config, 'use_expanded_feats', False)
            if use_exp:
                run_max = split_df['_run_len'].max() + 1e-8
                f['run_len_norm']    = (split_df['_run_len'] / run_max).values
                f['pos_in_run']      = split_df['_pos_norm'].values
                f['is_long_holiday'] = (split_df['_run_len'] >= 3).astype(np.float32).values
                f['is_weekend_hol']  = ((split_df['is_holiday'] == 1) &
                                        (split_df['is_weekend'] == 1)).astype(np.float32).values

        return f.values.astype(np.float32), split_df['d_to_holiday'].values.astype(np.float32)

    tr_feat, tr_d = _feats(train_df)
    va_feat, va_d = _feats(val_df)
    te_feat, te_d = _feats(test_df)

    # 코로나 구간 샘플 다운웨이팅
    covid_s = pd.Timestamp(config.covid_start)
    covid_e = pd.Timestamp(config.covid_end)
    n_tr = len(tr_feat) - config.seq_len - config.pred_len + 1
    sw = np.ones(n_tr, dtype=np.float32)
    for i in range(n_tr):
        d = train_df['date'].iloc[i + config.seq_len]
        if covid_s <= d <= covid_e:
            sw[i] = config.covid_weight

    res_lag = getattr(config, 'residual_lag', 0)

    train_ds = AirportDataset(tr_feat, tr_d, config.seq_len, config.pred_len, sw,  residual_lag=res_lag)
    val_ds   = AirportDataset(va_feat, va_d, config.seq_len, config.pred_len,      residual_lag=res_lag)
    test_ds  = AirportDataset(te_feat, te_d, config.seq_len, config.pred_len,      residual_lag=res_lag)

    return train_ds, val_ds, test_ds, scaler
